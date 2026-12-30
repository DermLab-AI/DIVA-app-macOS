"""An opt-in tour using one public slide and the normal DIVA analysis jobs."""
from pathlib import Path

from PySide6.QtCore import QPointF, Qt, QTimer
from PySide6.QtWidgets import QButtonGroup, QHBoxLayout, QToolBar, QWidget

from .slides import SAMPLE_DIR
from .widgets import OneLine, button, label


SAMPLE = SAMPLE_DIR / "svs" / "CMU-1-Small-Region.svs"
STEPS = ("Slide", "Tissue", "Nuclei", "Feature map")


class Demo(QToolBar):
    """Each step can be opened independently. Reuse saved runs after a restart."""

    def __init__(self, window):
        super().__init__("Guided demo", window)
        self.win = window
        self.slide = None
        self.job = None
        self.setMovable(False)
        self.setFloatable(False)
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(12, 6, 12, 6)
        layout.setSpacing(8)
        layout.addWidget(label("GUIDED DEMO"))
        self.steps = QButtonGroup(self)
        for index, title in enumerate(STEPS):
            b = button(f"{index + 1}   {title}")
            b.setCheckable(True)
            self.steps.addButton(b, index)
            layout.addWidget(b)
        self.steps.idClicked.connect(self.go)
        self.hint = OneLine()
        layout.addSpacing(6)
        layout.addWidget(self.hint, 1)
        self.addWidget(row)
        window.addToolBar(Qt.TopToolBarArea, self)
        self.timer = QTimer(self)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self._progress)
        QTimer.singleShot(0, self.start)

    def start(self):
        self.slide = next((s for s in self.win._library_slides() if Path(s.path) == SAMPLE), None)
        if self.slide is None or not SAMPLE.is_file():
            self.hint.setText("Restore CMU-1-Small-Region.svs in Sample slides, then reopen the demo.")
            return
        self.win.reveal_in_database(self.slide)
        self.go(0)

    def _saved(self, index):
        w = self.win
        kind = (None, "area", "nuclei", "pca")[index]
        for run in w.run_store.for_slide(w._cell_key(self.slide)):
            if run["kind"] != kind or run["record"].get("region"):
                continue
            if index == 1 and run["record"].get("method") != "color":
                continue
            return run
        return None

    def go(self, index):
        w, slide = self.win, self.slide
        if slide is None or self.job is not None:
            return
        self.steps.button(index).setChecked(True)
        w.open_slide(slide)
        if w.active is not slide or slide.error:
            self.hint.setText("DIVA could not open the sample slide.")
            return
        if not index:
            w.tools.tabs.setCurrentWidget(w.tools.annotate)
            for layer in ("tissue", "detections"):
                w.overlay_buttons[layer].setChecked(False)
            w.viewer.fit()
            self.hint.setText("Drag to pan or scroll to zoom. Choose Tissue to see the sample boundary.")
            return
        saved = self._saved(index)
        if saved is not None:
            self._show(index, saved)
            return
        before = len(w.jobs.jobs)
        if index == 1:
            w.tools.ai.host.find_tissue([slide])
        elif index == 2:
            w.tools.ai.host.run(w.tools.ai.builtin, [slide])
        else:
            w.run_pca([slide], mask=(None, None))
        if len(w.jobs.jobs) == before:
            self.hint.setText("Could not start the analysis. Check the models in the Train and Explore tabs.")
            return
        self.job = w.jobs.jobs[-1]
        for b in self.steps.buttons():
            b.setEnabled(False)
        self.timer.start()
        self._progress()

    def _progress(self):
        job = self.job
        if not job.ended:
            self.hint.setText(f"{job.title} …  {job.text}")
            return
        self.timer.stop()
        self.job = None
        for b in self.steps.buttons():
            b.setEnabled(True)
        index = self.steps.checkedId()
        result = self._saved(index)
        if result is None:
            self.hint.setText(job.message or f"Job {job.state}. Select the step to try again.")
        elif self.win.active is self.slide:
            self._show(index, result)
        else:
            self.hint.setText(f"{STEPS[index]} ready. Select the step to return to the demo slide.")

    def _show(self, index, run):
        w = self.win
        w.tools.tabs.setCurrentWidget(w.tools.explore if index == 3 else w.tools.results)
        w.show_run(self.slide, run["id"])
        w.overlay_buttons["detections"].setChecked(False)
        w.overlay_buttons["tissue"].setChecked(True)
        if index == 2:
            import numpy as np
            points = w.run_store.objects(run["id"])
            x, y = points["cx"], points["cy"]
            if len(x):
                # Centre the close-up on a real detection near the middle of the tissue.
                i = np.argmin((x - np.median(x)) ** 2 + (y - np.median(y)) ** 2)
                w.viewer.animate_to(1.0, QPointF(float(x[i]), float(y[i])), animated=False)
            self.hint.setText(f"{len(x):,} candidate nuclei across this slide. Each dot marks a detection.")
        else:
            w.viewer.fit()
            if index == 1:
                area = run["summary"]["total"] / 1e6
                self.hint.setText(f"{area:.2f} mm² of tissue. The mask separates stained tissue from background.")
            else:
                self.hint.setText("Similar colors mark regions with similar image features. Colors are not diagnoses.")
