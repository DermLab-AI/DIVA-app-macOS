"""Aligning slides from the slide list (right-click > Registrations…): the window with the slides' registrations, the
dialog for a new one, the progress panel while VALIS runs, the report and Export aligned images…. The work
itself is in align.py and align_export.py."""
import time
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QCheckBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton,
                               QHeaderView, QScrollArea, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from . import align, align_export, sessionlog, theme, widgets
from .chrome import PanelDialog, _buttons

PIC_W = 480                      # the report's overlay pictures, px wide


def _secs(s):
    s = int(round(s))
    return f"{s // 60}:{s % 60:02d}" if s >= 60 else f"{s} s"


def _about(s):
    """An estimate, said roughly: "About 3 min"."""
    m = int(round(s / 60))
    if m < 1:
        return "Under a minute"
    return f"About {m} min" if m < 90 else f"About {m // 60} h {m % 60:02d} min"


class RegistrationsDialog(PanelDialog):
    """The registrations that `slides` are in, newest first, what can be done with one, and New registration….
    `action` is what was asked for: "new", "report", "open" or "export" (with `current()`), or None."""

    def __init__(self, slides, found, can_open, parent=None):
        super().__init__(parent, resizable=True)
        self.found, self.can_open, self.action = list(found), can_open, None
        n = len(slides)
        self.setWindowTitle(f"Registrations of {n} slides" if n != 1 else f"Registrations of {slides[0].name}")
        v = QVBoxLayout(self.body)
        v.setContentsMargins(20, 4, 20, 16)
        v.setSpacing(10)
        self.empty = widgets.label("Not aligned yet. A new registration lines up two or more slides, so you can view "
                                   "them side by side.", "dim", wrap=True)
        self.empty.setVisible(not self.found)
        v.addWidget(self.empty)
        self.list = widgets.data_table(QTreeWidget())
        self.list.setHeaderLabels(["SLIDES", "REFERENCE", "ERROR", "MADE"])
        self.list.headerItem().setToolTip(2, "Error\nThe largest median error left on a slide")
        self.list.setRootIsDecorated(False)
        self.list.setIndentation(0)
        hd = self.list.header()
        hd.setStretchLastSection(False)
        hd.setSectionResizeMode(0, QHeaderView.Stretch)
        for c in (1, 2, 3):
            hd.setSectionResizeMode(c, QHeaderView.ResizeToContents)
        for a in self.found:
            names = [s["name"] for s in a["slides"]]
            errs = [p["median"] for p in (a["report"] or {}).get("pairs", []) if p["median"] is not None]
            it = QTreeWidgetItem(self.list, [", ".join(names), names[0], f"{max(errs):.2f} µm" if errs else "–",
                                             time.strftime("%Y-%m-%d %H:%M", time.localtime(a["started"]))])
            it.setToolTip(0, "\n".join(names))
        v.addWidget(self.list, 1)
        self.tools = QWidget()
        row = QHBoxLayout(self.tools)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        self.open_btn = self._tool(row, "Open registered slides", "open", "Side by side, locked together")
        self.report_btn = self._tool(row, "Report", "report", "Each slide over the reference, and the error left")
        self.export_btn = self._tool(row, "Export aligned images…", "export", "One OME-TIFF per slide")
        row.addStretch(1)
        v.addWidget(self.tools)
        self.list.setVisible(bool(self.found))
        self.tools.setVisible(bool(self.found))
        self.open_btn.setEnabled(can_open)
        if not can_open:
            self.open_btn.setToolTip("Open registered slides\nNeeds GPU drawing")
        buttons, self.new_btn, _close = _buttons(self, "New registration…", "Close")
        self.new_btn.clicked.disconnect()
        self.new_btn.clicked.connect(lambda: self._do("new"))
        v.addLayout(buttons)
        if self.found:
            self.list.setCurrentItem(self.list.topLevelItem(0))
            self.list.itemDoubleClicked.connect(lambda *_: self._do("report"))
            self.resize(660, min(520, 210 + 32 * len(self.found)))
        else:
            self.setFixedWidth(460)

    def _tool(self, row, text, action, tip):
        b = widgets.button(text)
        b.setAutoDefault(False)
        b.setToolTip(f"{text.rstrip('…')}\n{tip}")
        b.clicked.connect(lambda: self._do(action))
        row.addWidget(b)
        return b

    def _do(self, action):
        self.action = action
        self.accept()

    def current(self):
        i = self.list.indexOfTopLevelItem(self.list.currentItem()) if self.found else -1
        return self.found[i] if i >= 0 else None


class AlignDialog(PanelDialog):
    """Align N slides: which one is the reference."""

    def __init__(self, slides, parent=None, history=()):
        super().__init__(parent)
        self.slides = list(slides)
        self.history = list(history)
        self.mpx = [align.megapixels(s) for s in self.slides]
        self.setWindowTitle(f"Align {len(self.slides)} slides")
        self.setFixedWidth(460)
        v = QVBoxLayout(self.body)
        v.setContentsMargins(20, 4, 20, 16)
        v.setSpacing(10)
        self.reference = widgets._slim_combo([s.name for s in self.slides])
        self.reference.setToolTip("Reference\nThe others are aligned to it")
        self.reference.currentIndexChanged.connect(lambda _: self._update())
        v.addLayout(widgets.form_row("Reference", self.reference))
        self.moving = widgets.label("", "dim", wrap=True)
        v.addWidget(self.moving)
        self.time = widgets.label("", "dim")
        self.time.setToolTip("Time\nFrom this computer's last alignments")
        v.addWidget(self.time)
        self.problem = widgets.label("", "dim")
        theme.styled(self.problem, "color: @WARN;")
        v.addWidget(self.problem)
        v.addSpacing(4)
        buttons, self.ok, _cancel = _buttons(self, "Align")
        v.addLayout(buttons)
        self._update()

    def _update(self):
        estimate = _about(sum(align.estimate(self.history, self.mpx)))
        self.time.setText(estimate if self.history else f"{estimate} (initial estimate)")
        self.moving.setText("Align to reference: " + ", ".join(
            s.name for i, s in enumerate(self.slides) if i != self.reference.currentIndex()))
        why = align.problem(self.slides)
        self.problem.setText(why or "")
        self.problem.setVisible(bool(why))
        self.ok.setEnabled(why is None)

    def values(self):
        """The reference slide."""
        return self.slides[self.reference.currentIndex()]


class ExportDialog(PanelDialog):
    """Export aligned images: which of the alignment's slides, and the folder."""

    def __init__(self, a, parent=None, history=()):
        super().__init__(parent)
        self.a = a
        self.folder = None
        self.history = list(history)
        self.mpx = list((a.get("report") or {}).get("mpx") or [0.0] * len(a["slides"]))
        self.setWindowTitle("Export aligned images")
        self.setFixedWidth(460)
        v = QVBoxLayout(self.body)
        v.setContentsMargins(20, 4, 20, 16)
        v.setSpacing(8)
        v.addWidget(widgets.label("SLIDES", "sectionTitle"))
        self.checks = []
        for i, s in enumerate(a["slides"]):
            c = QCheckBox(s["name"] + ("  (reference)" if i == 0 else ""))
            c.setChecked(True)
            c.setToolTip(f"{s['name']}\nWritten as {align_export.image_file(a, i)}")
            c.toggled.connect(self._update)
            v.addWidget(c)
            self.checks.append(c)
        v.addSpacing(4)
        row = QHBoxLayout()
        row.setSpacing(8)
        self.folder_btn = widgets.button("Folder…")
        self.folder_btn.clicked.connect(self._choose)
        row.addWidget(self.folder_btn)
        self.folder_label = widgets.OneLine("")
        self.folder_label.setObjectName("dim")
        row.addWidget(self.folder_label, 1)
        v.addLayout(row)
        self.replaces = widgets.label("", "dim")
        v.addWidget(self.replaces)
        self.time = widgets.label("", "dim")
        self.time.setToolTip("Time\nFrom this computer's last exports")
        v.addWidget(self.time)
        self.problem = widgets.label("", "dim")
        theme.styled(self.problem, "color: @WARN;")
        v.addWidget(self.problem)
        v.addSpacing(4)
        buttons, self.ok, _cancel = _buttons(self, "Export")
        v.addLayout(buttons)
        self._update()

    def which(self):
        return [i for i, c in enumerate(self.checks) if c.isChecked()]

    def _choose(self):
        f = QFileDialog.getExistingDirectory(self, "Export the aligned images to",
                                             str(Path(self.a["slides"][0]["path"]).parent))
        if f:
            self.folder = f
        self._update()

    def _update(self):
        which = self.which()
        self.folder_label.setText(self.folder or "")
        n = sum((Path(self.folder) / align_export.image_file(self.a, i)).exists() for i in which) if self.folder else 0
        self.replaces.setText(f"Replaces {n} file{'s' * (n != 1)} there" if n else "")
        self.replaces.setVisible(bool(n))
        self.time.setText(_about(sum(align.export_estimate(self.history, [self.mpx[i] for i in which]))))
        missing = next((self.a["slides"][i]["name"] for i in which
                        if not Path(self.a["slides"][i]["path"]).exists()), None)
        why = ("Choose slides to export" if not which else f"{missing}: file not found" if missing
               else "Choose a folder" if not self.folder else None)
        self.problem.setText(why or "")
        self.problem.setVisible(bool(why))
        self.ok.setEnabled(why is None)

    def values(self):
        """(slide indexes, folder)."""
        return self.which(), self.folder


class AlignProgress(PanelDialog):
    """Aligning N slides (or exporting their images): each step (done, now, to come), the time so far, Cancel.
    Closing it only hides it."""

    def __init__(self, n, parent=None, estimate=None, title=None):
        super().__init__(parent)
        self.setModal(False)
        self.estimate = list(estimate or [])
        self.setWindowTitle(title or f"Aligning {n} slides")
        self.setFixedWidth(360)
        v = QVBoxLayout(self.body)
        v.setContentsMargins(20, 4, 20, 16)
        v.setSpacing(6)
        self.rows = QVBoxLayout()
        self.rows.setSpacing(5)
        v.addLayout(self.rows)
        v.addSpacing(6)
        row = QHBoxLayout()
        self.elapsed = widgets.label("", "dim")
        row.addWidget(self.elapsed, 1)
        self.cancel_btn = widgets.button("Cancel")
        self.cancel_btn.setMinimumWidth(88)
        row.addWidget(self.cancel_btn)
        v.addLayout(row)
        self.close_button.clicked.disconnect()
        self.close_button.clicked.connect(self.hide)
        self.close_button.setToolTip("Hide\nIt keeps going")
        self.labels, self.names, self.current, self.extra = [], [], -1, ""
        self.pending = widgets.label("Starting worker…", "dim")
        self.rows.addWidget(self.pending)
        self.t0 = self.t_step = time.time()
        self.timer = QTimer(self, interval=1000, timeout=self._tick)
        self.timer.start()
        self._tick()

    def set_steps(self, names):
        names = list(names)
        if names == self.names:
            return
        for old in self.labels:
            self.rows.removeWidget(old)
            old.deleteLater()
        self.labels.clear()
        self.names = names
        for n in names:
            lb = widgets.label("")
            self.rows.addWidget(lb)
            self.labels.append(lb)
        self._paint()

    def set_step(self, k, extra=""):
        if k != self.current:
            self.t_step = time.time()
        self.current, self.extra = k, extra
        self.pending.setVisible(k < 0)
        self._paint()
        self._tick()

    def left(self):
        """Seconds still to go by the estimate, or None (no estimate, or the current step is over it)."""
        if not self.estimate or self.current < 0 or self.current >= len(self.estimate):
            return None
        now = self.estimate[self.current] - (time.time() - self.t_step)
        if now <= 0:
            return None
        return now + sum(self.estimate[self.current + 1:])

    def _paint(self):
        for k, (lb, name) in enumerate(zip(self.labels, self.names)):
            if k < self.current:
                lb.setText(f"✓  {name}")
                theme.styled(lb, "color: @TEXT_DIM;")
            elif k == self.current:
                lb.setText(f"●  {name}" + (f"  {self.extra}" if self.extra else ""))
                theme.styled(lb, "color: @TEXT;")
            else:
                lb.setText(f"○  {name}")
                theme.styled(lb, "color: @TEXT_FAINT;")

    def _tick(self):
        left = self.left()
        self.elapsed.setText(_secs(time.time() - self.t0)
                             + (f", about {_secs(max(10, round(left / 10) * 10))} left" if left else ""))

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Escape:
            self.hide()
            return
        super().keyPressEvent(e)


class AlignReport(PanelDialog):
    """An alignment's report: per slide, its overlay on the reference and the error left."""

    def __init__(self, a, data, parent=None, export=None, open_linked=None):
        """`export`: f() for Export aligned images… (None: this alignment can't); `open_linked`: f() for Open
        registered slides (None: can't here)."""
        super().__init__(parent, resizable=True)
        self.setModal(False)
        self.setWindowTitle("Alignment report")
        rep = a["report"] or {}
        v = QVBoxLayout(self.body)
        v.setContentsMargins(20, 4, 20, 16)
        v.setSpacing(8)
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(a["started"]))
        v.addWidget(widgets.label(f"Reference {a['slides'][0]['name']}, {when}, {_secs(rep.get('total', 0))}",
                                  "dim", wrap=True))
        if rep.get("images"):                         # (written while aligning, before DIVA 0.3.0)
            v.addWidget(widgets.label(f"Aligned images: {rep['images']}", "dim", wrap=True))
        inner = QWidget()
        g = QVBoxLayout(inner)
        g.setContentsMargins(0, 0, 0, 0)
        g.setSpacing(12)
        for p in rep.get("pairs", []):
            g.addWidget(self._pair(p, data))
        g.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(inner)
        v.addWidget(scroll, 1)
        row, _ok, _c = _buttons(self, "Close", cancel_text=None)
        self.export_btn = QPushButton("Export aligned images…")
        self.export_btn.setToolTip("Export aligned images\nOne OME-TIFF per slide" if export
                                   else "Export aligned images\nAlign again first: made before DIVA 0.3.0")
        self.export_btn.setEnabled(export is not None)
        if export is not None:
            self.export_btn.clicked.connect(export)
        row.insertWidget(0, self.export_btn)
        self.open_btn = QPushButton("Open registered slides")
        self.open_btn.setToolTip("Open registered slides\nSide by side, locked together" if open_linked
                                 else "Open registered slides\nNeeds GPU drawing")
        self.open_btn.setEnabled(open_linked is not None)
        if open_linked is not None:
            self.open_btn.clicked.connect(open_linked)
        row.insertWidget(0, self.open_btn)
        v.addLayout(row)
        n = len(rep.get("pairs", []))
        self.resize(PIC_W + 100, min(820, 170 + (PIC_W * 3 // 4 + 70) * n))

    def _pair(self, p, data):
        box = QFrame()
        lay = QGridLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setHorizontalSpacing(10)
        lay.setVerticalSpacing(4)
        lay.addWidget(widgets.label(p["name"]), 0, 0)
        measured = p["median"] is not None
        score = widgets.label(f"{p['median']:.2f} µm" if measured else "Not measured")
        score.setStyleSheet("font-weight: 600;")
        score.setToolTip("Error left (median)\nMeasured on tissue patches the alignment didn't use")
        lay.addWidget(score, 0, 1, Qt.AlignRight)
        e = widgets.label(f"90 % under {p['p90']:.2f} µm, {p['n']} patches" if measured
                          else "No tissue patches to compare", "dim")
        lay.addWidget(e, 1, 0, 1, 2)
        ov = data.get(f"overlay{p['index']}") if data else None
        if ov is not None:
            h, w = ov.shape[:2]
            img = QImage(ov.tobytes(), w, h, 3 * w, QImage.Format_RGB888).copy()
            pic = QLabel()
            pic.setPixmap(QPixmap.fromImage(img).scaledToWidth(PIC_W, Qt.SmoothTransformation))
            pic.setToolTip("Reference magenta, this slide green\nGray where they match")
            lay.addWidget(pic, 2, 0, 1, 2)
        lay.setColumnStretch(0, 1)
        return box


class AlignHost:
    """Aligning, for the main window: the slide list's Registrations… and what it leads to.
    Aligning and exporting go through the main window's job queue (jobs.py): the dialog at the click, the work on
    its turn."""

    def __init__(self, win):
        self.w = win
        self.store = align.AlignStore(win._store) if win._store is not None else None
        self.job = None
        self.progress = None
        self.report = None
        self._aid = None
        self._export = None                              # (alignment id, folder, megapixels) while exporting

    # ---- what the slide list asks
    def has_report(self, slide):
        return self.store is not None and bool(self.store.for_slide(align.slide_key(slide)))

    def busy(self):
        return self.job is not None

    def open_registrations(self, slides):
        """Registrations…: the ones these slides are in, and a new one."""
        slides, found = list(slides), {}
        if self.store is not None:
            for s in slides:
                found.update((a["id"], a) for a in self.store.for_slide(align.slide_key(s)))
        dlg = RegistrationsDialog(slides, [found[i] for i in sorted(found, reverse=True)], self.w.slides.can_link(),
                                  self.w)
        if not dlg.exec():
            return
        a = dlg.current()
        if dlg.action == "new":
            self.new(slides)
        elif a is not None and dlg.action == "report":
            self.show_report(a)
        elif a is not None and dlg.action == "open":
            self.w.open_registered(slides[0] if len(slides) == 1 else None, a)
        elif a is not None:
            self.export(a)

    def new(self, slides):
        """New registration…: with one slide, first choose the ones to align it with."""
        if len(slides) < 2:
            from .pickers import SlidePicker
            dlg = SlidePicker(self.w.library.roots if self.w.library is not None else [], slides, self.w)
            dlg.setWindowTitle("Choose slides to align")
            if not dlg.exec():
                return
            slides = dlg.chosen()
        self.start(slides)

    def start(self, slides):
        w = self.w
        if self.store is None:
            w.notify("Can't align: the database is read-only")
            return
        dlg = AlignDialog(slides, w, self.store.history())
        if not dlg.exec():
            return
        self.queue(list(slides), dlg.values())

    def queue(self, slides, ref):
        """The alignment of `slides` onto `ref`, queued (after the dialog, or a saved job asked for again)."""
        w = self.w
        slides = list(slides)
        w.queue_job("align", f"Align {len(slides)} slides", [ref] + [s for s in slides if s is not ref],
                    lambda: self._launch_align(slides, ref), cancel=self.cancel,
                    open_result=lambda j: self.show_report(self.store.get(j.worker.aid)),
                    steps=align.step_names(), spec={"how": "align", "slides": [w._cell_key(s) for s in slides], "ref": w._cell_key(ref)})

    def _launch_align(self, slides, ref):
        """Its turn in the queue: the alignment, with its progress panel, ready to start."""
        w = self.w
        job = self.job = align.AlignJob(slides, ref, w)
        self._aid = job.aid = self.store.start(job.slides, {})["id"]
        self.progress = AlignProgress(len(slides), w, align.estimate(self.store.history(), job.mpx))
        self.progress.cancel_btn.clicked.connect(self.cancel)
        self.progress.set_steps(align.step_names())
        job.steps.connect(self.progress.set_steps)
        job.step.connect(self._step)
        job.done.connect(self._done)
        job.failed.connect(self._failed)
        self.progress.show()
        return job

    def _step(self, k, extra):
        if self.progress is not None:
            self.progress.set_step(k, extra)
            if 0 <= k < len(self.progress.names):
                sessionlog.log("job", f"aligning: {self.progress.names[k]} {extra}".rstrip())

    def cancel(self):
        if self.job is not None:
            self.job.cancel()

    def _end(self):
        shown = self.progress is not None and self.progress.isVisible()
        if self.progress is not None:
            self.progress.timer.stop()
            self.progress.close()
            self.progress.deleteLater()
        self.progress, self.job = None, None
        return shown

    def _done(self, report, data):
        n = len(report.get("pairs", [])) + 1
        self.store.finish(self._aid, report, data)
        errs = ", ".join(f"{p['name']} {p['median']:.2f} µm" if p["median"] is not None else f"{p['name']} not measured"
                         for p in report.get("pairs", []))
        sessionlog.log("job", f"aligned {n} slides in {_secs(report.get('total', 0))}: {errs}")
        if self._end():
            self.show_report(self.store.get(self._aid))
        else:
            self.w.notify(f"{n} slides aligned. Right-click one, Registrations…, for the report")

    def _failed(self, message, cancelled):
        self.store.fail(self._aid, message, cancelled)
        self._end()
        self.w.notify("Alignment canceled" if cancelled else f"Couldn't align: {message}")

    def shutdown(self):
        if self.job is not None:
            self.job.cancel()
            if self._export is not None and self.job.thread is not None:
                self.job.thread.join(10)                 # (it removes its half-written file)

    # ---- the report
    def show_report(self, a):
        if self.report is not None:
            self.report.close()
        data = self.store.data(a["id"])
        ok = align_export.can_export(data)
        can = getattr(self.w, "open_registered", None) is not None and self.w.slides.can_link() and bool(data) and "g1_to_ref" in data
        def open_registered():
            if self.w.open_registered(a=a):
                self.report.close()
                jobs = getattr(self.w, "jobs_window", None)
                if jobs is not None:
                    jobs.close()

        self.report = AlignReport(a, data, self.w, (lambda: self.export(a)) if ok else None,
                                  open_registered if can else None)
        self.report.show()

    # ---- exporting the aligned images
    def open_export(self, slide):
        found = self.store.for_slide(align.slide_key(slide)) if self.store is not None else []
        if not found:
            self.w.notify("Can't export: this slide isn't aligned")
            return
        self.export(found[0])

    def export(self, a):
        w = self.w
        data = self.store.data(a["id"])
        if not align_export.can_export(data):
            w.notify("Can't export: align these slides again (aligned before DIVA 0.3.0)")
            return
        dlg = ExportDialog(a, w, self.store.history())
        if not dlg.exec():
            return
        which, folder = dlg.values()
        self.queue_export(a, which, folder)

    def queue_export(self, a, which, folder):
        """Exporting alignment `a`'s slides `which` into `folder`, queued (after the dialog, or a saved job)."""
        w = self.w
        data = self.store.data(a["id"])
        which = list(which)
        allmpx = list((a.get("report") or {}).get("mpx") or [0.0] * len(a["slides"]))
        mpx = [allmpx[i] if i < len(allmpx) else 0.0 for i in which]
        folder = Path(folder)
        n = len(which)
        names = [a["slides"][i]["name"] for i in which]

        def open_folder(_j):
            from PySide6.QtCore import QUrl
            from PySide6.QtGui import QDesktopServices
            if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder))):
                w.notify(f"Can't open {folder}")
        w.queue_job("export", f"Export {n} aligned image{'s' * (n != 1)}", names,
                    lambda: self._launch_export(a, data, folder, which, mpx), cancel=self.cancel, steps=names,
                    open_result=open_folder,
                    spec={"how": "export", "alignment": a["id"], "which": which, "folder": str(folder), "slides": []})

    def _launch_export(self, a, data, folder, which, mpx):
        """Its turn in the queue: the export, with its progress panel, ready to start."""
        w = self.w
        job = self.job = align_export.ExportJob(a, data, folder, which, w)
        self._export = (a["id"], folder, sum(m or 0.0 for m in mpx))
        n = len(which)
        self.progress = AlignProgress(n, w, align.export_estimate(self.store.history(), mpx),
                                      title=f"Exporting {n} aligned image{'s' * (n != 1)}")
        self.progress.set_steps([a["slides"][i]["name"] for i in which])
        self.progress.cancel_btn.clicked.connect(self.cancel)
        job.step.connect(self._export_step)
        job.done.connect(self._exported)
        job.failed.connect(self._export_failed)
        self.progress.show()
        return job

    def _export_step(self, k, extra):
        if self.progress is not None:
            if k != self.progress.current:
                sessionlog.log("job", f"exporting: {self.progress.names[k]}")
            self.progress.set_step(k, extra)

    def _exported(self, files, seconds):
        aid, folder, mpx = self._export
        self.store.note_export(aid, folder, mpx, seconds)
        self._export = None
        from . import exports
        exports.record("Aligned images", f"alignment {aid}", files,
                       [Path(f).name.split("_slide")[0] for f in files])
        sessionlog.log("job", f"exported {len(files)} aligned images in {_secs(seconds)}: " + ", ".join(files))
        self._end()
        n = len(files)
        self.w.notify(f"{n} aligned image{'s' * (n != 1)} written to {folder}")

    def _export_failed(self, message, cancelled):
        self._export = None
        self._end()
        self.w.notify("Export canceled" if cancelled else f"Couldn't export: {message}")
