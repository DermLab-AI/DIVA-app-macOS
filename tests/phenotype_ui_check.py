"""Exercise the phenotyper through DIVA's Train tab with real workers and slide images."""

from pathlib import Path
import os
import sys
import tempfile
import threading
import time
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import QEventLoop, QPointF, QSettings, QTimer, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

ROOT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(ROOT))
if not os.environ.get("DIVA_DATA"):
    os.environ["DIVA_DATA"] = tempfile.mkdtemp(prefix="diva_phenotype_ui_")
DATA = Path(os.environ["DIVA_DATA"])

from workbench import cells, dialogs, live_preview, runs, sessionlog, theme  # noqa: E402
from workbench.app import MainWindow  # noqa: E402
from workbench.train_host import PhenotypeTrainJob  # noqa: E402

dialogs.settings = lambda: QSettings(str(DATA / "preferences.ini"), QSettings.IniFormat)
NAMES = ("Class A", "Class B")
LOGGED, _log = [], sessionlog.log
sessionlog.log = lambda kind, text: (LOGGED.append(text), _log(kind, text))[1]


def check(description, condition):
    if not condition:
        raise AssertionError(description)
    print(f"PASS {description}", flush=True)


def wait(ms):
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


def wait_for(condition, seconds=45):
    end = time.monotonic() + seconds
    while not condition() and time.monotonic() < end:
        wait(25)
    return bool(condition())


def click(button):
    QTest.mouseClick(button, Qt.LeftButton)


def import_painted_classes(tab):
    selected = []

    def choose_action():
        popup = QApplication.activePopupWidget()
        if popup is not None:
            action = next((a for a in popup.actions() if a.text() == "Import all painted classes"), None)
            if action is not None:
                action.trigger()
                selected.append(action.text())
            popup.close()

    # Let the tab finish laying out. QMenu.exec runs the next UI turn
    # with its popup open, even if macOS deactivates the window shortly after.
    wait(100)
    QTimer.singleShot(0, choose_action)
    click(tab.add_class_btn)
    return selected


def label_fixture(win, slide):
    slide.open()
    # Independent sample images with deterministic labels. The test measures workflow, not biological accuracy.
    axis = np.linspace(-440, 440, 10, dtype=np.float32)
    x, y = np.meshgrid(slide.width / 2 + axis, slide.height / 2 + axis)
    parity = np.indices(x.shape).sum(axis=0).ravel() % 2
    xy = np.column_stack((x.ravel(), y.ravel()))
    annotations = win.cell_set(slide) or win._empty_cell_set(slide)      # detected dots, without a class
    win.annotation_doc(slide).push_step("add dots", annotations.add_cells(
        xy[:, 0], xy[:, 1], cells.UNASSIGNED, 255, np.zeros(len(xy), np.uint8)))
    for name, color in zip(NAMES, ("#e86599", "#8266e2"), strict=True):
        annotations.add_class(name, color)
    for k in range(len(NAMES)):
        annotations.edit(np.flatnonzero(parity == k), cls=k)
    annotations.add_cell(xy[0, 0] + 12, xy[0, 1])
    return xy


def store_nucleus_run(win, slide, xy):
    key = win._cell_key(slide)
    run = win.run_store.start(key, "nuclei", "Fixture nuclei", runs.base_record(slide))
    summary, objects = runs.nuclei_stats(xy[:, 0], xy[:, 1], np.ones(len(xy)), slide.mpp, 0.0)
    win.run_store.finish(run["id"], summary, objects)
    return run["id"]


def same_weights(left, right):
    return left.keys() == right.keys() and all(np.array_equal(value, right[k]) for k, value in left.items())


class Epochs:
    """Record the raw validation events before the display curve can be downsampled."""

    def __init__(self, job):
        self.losses = []
        self.pending = None
        self.best = None
        self.head = None
        job.curve.connect(self.curve)
        job.snapshot.connect(self.snapshot)

    def curve(self, curve):
        self.pending = curve["val"][-1]

    def snapshot(self, weights):
        loss = self.pending
        self.losses.append(loss)
        if loss is not None and np.isfinite(loss) and (self.best is None or loss < self.best[1]):
            self.best = len(self.losses), loss
            self.head = weights


def cancel_startup(win, tab, model):
    ready = threading.Event()
    release = threading.Event()
    send_worker_events = PhenotypeTrainJob._train_worker
    original_head = model["head"]
    original_checkpoint = model["curve"]["checkpoint"]
    events = []

    def gate_worker(job, samples, on_device, on_epoch):
        def report_device(device):
            ready.set()
            if not release.wait(45):
                raise RuntimeError("The test timed out before releasing the worker.")
            on_device(device)

        return send_worker_events(job, samples, report_device, on_epoch)

    with patch.object(PhenotypeTrainJob, "_train_worker", gate_worker):
        click(tab.continue_btn)
        job = win.tissue_job
        check("Continue starts a subprocess with the saved weights",
              isinstance(job, PhenotypeTrainJob) and job.initial is original_head)
        job.stage.connect(events.append)
        job.snapshot.connect(lambda _head: events.append("epoch"))
        try:
            check("a real worker reaches the startup boundary", wait_for(ready.is_set))
            click(tab.train_btn)
            check("Stop immediately says Canceling during startup",
                  tab.train_btn.text() == "Canceling…" and tab.run_status.text() == "Canceling…"
                  and not tab.train_btn.isEnabled())
            job.progress.emit("Training phenotyper on a late device message…", 0.0)
            wait(40)
            check("queued progress cannot replace the Canceling message", tab.run_status.text() == "Canceling…")
        finally:
            release.set()
        check("the canceled worker exits without a late training or epoch event",
              wait_for(lambda: win.tissue_job is None and not job.thread.is_alive())
              and "training" not in events and "epoch" not in events and job._flags is None
              and tab.run_status.text() == "Stopped.")
    check("canceling startup preserves the previously saved head and checkpoint",
          model["head"] is original_head and model["curve"]["checkpoint"] == original_checkpoint)


def run_model(win, tab, mode, pan=None):
    tab.run_scope.setCurrentIndex(tab.run_scope.findData(mode))
    last = max(run["id"] for run in win.run_store.all())
    blocker = None
    if pan is not None:
        blocker = win.jobs.submit("test", "Hold the queue for the pan test", [], lambda: None, ready=lambda: False)
    try:
        click(tab.run_btn)
        if blocker is not None:
            check("the field-of-view run waits behind an existing job", len(win.jobs.queued()) == 2)
            win.viewer._set_view(win.viewer.transform().m11(), pan)
    finally:
        if blocker is not None:
            win.jobs.cancel(blocker)

    def finished():
        return next((r for r in win.run_store.all() if r["id"] > last and r["status"] == "done"), None)

    check(f"the phenotyper completes the {mode} run from the Run button", wait_for(finished))
    result = finished()
    check(f"the {mode} run opens a saved phenotype result", result["kind"] == "phenotype"
          and win.shown_run(win.active)["id"] == result["id"])
    check(f"the log says where the {mode} run's time went", any(
        t.startswith(f"run {result['id']} steps: ") and "other" in t for t in LOGGED))
    return result, win.run_store.objects(result["id"])


def main():
    app = QApplication.instance() or QApplication([])
    theme.apply(app)
    win = MainWindow()
    win.resize(1440, 940)
    win.show()
    QTest.qWaitForWindowExposed(win)
    tab, view = win.tools.ai, win.viewer
    view.animate = False
    available = {slide.name: slide for slide in win._library_slides()}
    slide = available["CMU-1-Small-Region.svs"]
    other = available["CMU-3.svs"]
    win.open_slide(slide)
    wait(250)
    points = label_fixture(win, slide)
    label_fixture(win, other)
    detector_run = store_nucleus_run(win, slide, points)
    center = QPointF(slide.width / 2, slide.height / 2)
    view._set_view(1.0, center)

    win.tools.tabs.setCurrentWidget(tab)
    tab.new_model("phenotype")
    tab._finish_rename()
    check("the Train tab offers a phenotyper that requires painted classes",
          tab.is_phenotype() and not tab.train_btn.isEnabled())
    selected = import_painted_classes(tab)
    model = tab.model
    check("the Classes menu imports exactly the painted classes",
          selected and [c["name"] for c in model["classes"]] == list(NAMES)
          and tab.train_btn.isEnabled())
    check("both labeled slides show their per-class counts",
          {s.name for s in tab.training_slides()} == {slide.name, other.name}
          and all(list(counts) == [50, 50] for _slide, _key, counts in tab._summary))
    row = tab.slide_list.topLevelItem(0)
    row_name = row.text(0)
    row.setCheckState(0, Qt.Unchecked)
    check("the checked slides control the training inputs", wait_for(lambda: len(tab.training_slides()) == 1))
    row = next(tab.slide_list.topLevelItem(i) for i in range(tab.slide_list.topLevelItemCount())
               if tab.slide_list.topLevelItem(i).text(0) == row_name)
    row.setCheckState(0, Qt.Checked)
    check("both slides are included again", wait_for(lambda: len(tab.training_slides()) == 2))
    check("validation defaults to held-out areas", tab.val_mode.currentData() == model["val_mode"] == "areas")
    tab.val_mode.setFocus()
    QTest.keyClick(tab.val_mode, Qt.Key_End)
    check("the validation control selects whole-slide holdout", model["val_mode"] == "slides")
    tab.set_left_out([other])
    check("one physical image produces a visible validation warning",
          "No separate labeled slides" in tab.validation_hint.text())
    prompts = []
    with patch.object(tab.host, "confirm", lambda *args: prompts.append(args) or False):
        click(tab.train_btn)
    check("training does not silently drop validation", win.tissue_job is None and bool(prompts))
    tab.set_left_out([other], out=False)

    click(tab.train_btn)
    job = win.tissue_job
    check("Start launches the phenotype job and leaves Live Preview closed",
          isinstance(job, PhenotypeTrainJob) and not win.live_preview.isChecked() and not view.lp_snap)
    tab.preview_btn.click()
    check("its button opens Live Preview while it trains", win.live_preview.isChecked())
    epochs = Epochs(job)
    try:
        check("the real training worker returns validation loss", wait_for(lambda: epochs.best is not None, 90))
        check("training keeps running until Stop", wait_for(lambda: len(epochs.losses) >= 5)
              and win.tissue_job is job and tab.train_btn.text() == "Stop")
        wait(4500)
        check("training is still running past the first few seconds",
              win.tissue_job is job and tab.train_btn.text() == "Stop")
    finally:
        if win.tissue_job is job and tab.train_btn.text() == "Stop":
            click(tab.train_btn)
    check("Stop saves a trained model", wait_for(lambda: win.tissue_job is None, 90) and model["trained"])
    metrics = model["metrics"]
    check(f"the worker trained on {metrics['device']} and validated on the other slide",
          metrics["validated_on"] == "whole slides" and metrics["validation_cells"] == 100)
    check("the saved head and graph marker come from the lowest validation loss",
          (metrics["saved_epoch"], metrics["validation_loss"]) == epochs.best
          and same_weights(model["head"], epochs.head)
          and tab.curve.checkpoint == model["curve"]["checkpoint"])
    win._store.flush()
    reloaded = next(m for m in win.model_store.all() if m["id"] == model["id"])
    check("the best checkpoint and its weights survive reloading",
          reloaded["metrics"] == metrics and same_weights(reloaded["head"], model["head"]))
    check("Live Preview renders the trained phenotyper at its own resolution",
          wait_for(lambda: view.lp_snap and view.lp_image is not None and "training" not in view.lp_note)
          and abs(view.transform().m11() - live_preview.model_scale(slide, .5)) < 1e-6)
    nontransparent = np.frombuffer(view.lp_image.constBits(), dtype=np.uint8).reshape(-1, 4)[:, 3]
    check("Live Preview contains classified nucleus dots", nontransparent.any())

    cancel_startup(win, tab, model)

    win.live_preview.setChecked(False)
    check("the Run list: the slide and the view (no layer has shapes yet), and no second menu",
          [tab.run_scope.itemData(i) for i in range(tab.run_scope.count())] == ["slide", "view"]
          and not hasattr(tab, "nucleus_input"))
    full, full_objects = run_model(win, tab, "slide")
    np.testing.assert_array_equal(np.column_stack((full_objects["cx"], full_objects["cy"])), points)
    check("the whole-slide run uses the saved nuclei and publishes their classes to Review",
          full["record"].get("region") is None and full["record"]["source_nuclei_run"] == detector_run
          and sum(c["count"] for c in full["summary"]["classes"]) == len(points)
          and np.isfinite(full_objects["score"]).all())

    view._set_view(2.1, center)
    rect = view.mapToScene(view.viewport().rect()).boundingRect()
    x0, y0 = max(0, int(np.floor(rect.left()))), max(0, int(np.floor(rect.top())))
    x1, y1 = min(slide.width, int(np.ceil(rect.right()))), min(slide.height, int(np.ceil(rect.bottom())))
    field, field_objects = run_model(win, tab, "view", pan=center + QPointF(380, 240))
    keep = (points[:, 0] >= x0) & (points[:, 0] < x1) & (points[:, 1] >= y0) & (points[:, 1] < y1)
    check("the queued field run uses the original view even after panning",
          list(field["record"]["region"]) == [x0, y0, x1 - x0, y1 - y0]
          and 0 < len(field_objects["cx"]) < len(points)
          and np.array_equal(np.column_stack((field_objects["cx"], field_objects["cy"])), points[keep])
          and np.array_equal(field_objects["cls"], full_objects["cls"][keep]))
    from workbench import annotations as anno
    doc = win.annotation_doc(slide)
    layer = doc.new_layer()
    doc.layers.append(layer)
    cut = float(np.median(points[:, 0]))
    layer.annos.append(anno.Annotation(anno.polygon([(0, 0), (cut, 0), (cut, slide.height), (0, slide.height)]),
                                       "polygon"))
    layer.changed(); doc.changed(layer); wait(100)
    check("a layer with shapes is offered as a place to run",
          tab.run_scope.findData(f"layer:{layer.name}") >= 0)
    part, part_objects = run_model(win, tab, f"layer:{layer.name}")
    inside = points[:, 0] < cut
    check("a layer run classifies only the nuclei inside its shapes, and records the layer",
          part["record"]["layer"] == layer.name and 0 < len(part_objects["cx"]) < len(points)
          and abs(len(part_objects["cx"]) - int(inside.sum())) <= 1)
    tab.run_scope.setCurrentIndex(tab.run_scope.findData("slide"))
    edited, edited_objects = run_model(win, tab, "slide")

    rv, cs = win.tools.results, win.cell_set(slide)
    win.tools.tabs.setCurrentWidget(rv)
    wait(150)
    cs.data["flags"][:5] = 0                  # five dots nobody labeled
    cs.data["cls"][:5] = cells.UNASSIGNED
    before = cs.data.copy()
    check("Review offers Add to Cells for a phenotype run",
          rv.convert_btn.isVisible() and rv.convert_btn.text() == "Add to Cells" and rv.convert_btn.isEnabled())
    click(rv.convert_btn)
    wait(150)
    names = [c["name"] for c in edited["summary"]["classes"]]
    at = {(round(float(x)), round(float(y))): int(k)      # each nucleus's class in the run
          for x, y, k in zip(edited_objects["cx"], edited_objects["cy"], edited_objects["cls"])}
    n = len(before)
    new = cs.data[n:]
    check("Add to Cells adds the run's dots in classes of their own, leaving the others, without marking them as labels",
          len(new) == len(edited_objects["cx"]) and np.array_equal(cs.data[:n], before)
          and cs.class_of_run(edited["id"]) is not None and not new["flags"].any()
          and all(cs.class_name(int(d["cls"])).startswith(names[at[(round(float(d["x"])), round(float(d["y"])))]]) for d in new))
    win.annotation_doc(slide).undo()
    check("one undo takes the phenotype classes back off", np.array_equal(cs.data, before))
    win.tools.tabs.setCurrentWidget(tab)
    wait(150)
    check("a two-class phenotyper shows its cut-off: the second class at 50 % at first",
          tab.cutoff_box.isVisible() and tab.cutoff_class.currentText() == NAMES[1]
          and tab.cutoff_row.val.text() == "50 %")
    tab.cutoff_row.slider.setValue(19)
    check("... and keeps a new one", tab.model["cutoff"] == {"class": NAMES[1], "at": 95})
    strict, strict_objects = run_model(win, tab, "slide")
    check("a higher cut-off calls that class less often, and the run records the cut-off",
          strict["record"]["cutoff"] == {"class": NAMES[1], "at": 95}
          and (strict_objects["cls"] == 1).sum() <= (edited_objects["cls"] == 1).sum()
          and np.all(strict_objects["score"] >= 0.05))
    tab.new_model("quick")
    tab._finish_rename()
    check("a new model never inherits another model's completed run or training status",
          not tab.use_status.text() and not tab.run_status.text())
    tab.close_model()
    tab.set_busy(True, "Finding nuclei…", run=True, model=tab.host.detector_model())
    tab.refresh_counts()
    check("Open saved is disabled only while another job is active", not tab.open_btn.isEnabled())
    tab.set_busy(False)
    check("finishing a Label detector job immediately enables Open saved", tab.open_btn.isEnabled())
    win.close()


if __name__ == "__main__":
    main()
