"""The job queue (the Jobs menu): work that takes time and computing power, except training, run one job at a time
in the order it was asked for. Aligning slides, exporting aligned images, embeddings and PCA colors, running a
trained model and finding nuclei all go through it: they share the processor, graphics card and memory, so two at
once would each go slower, and could run out of memory.

A job is asked for where it always was, and its dialog and checks happen then. The work itself starts when its turn
comes: `launch()` prepares it (the host's own progress display included) and returns the worker (align.AlignJob,
align_export.ExportJob, features.PcaJob, tissue_model.RunJob, nuclei.NucleiJob) unstarted; the queue listens to it,
then starts it. Its signals say how far it is and when it ends. `ready()` (optional) holds a job at the head of the
queue while it returns False: a model run waits for training to end, since they share the Train tab.

Each job also carries a `spec`: what was chosen at the click, as plain data ({"how": ..., slides by key, ...}).
The main window saves the unfinished jobs' specs in the database whenever the queue changes; at the next start it
offers to queue them again (a job that was running starts over). The Jobs window lists this session's jobs;
Analysis runs… is the lasting record of results."""
import time

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QHBoxLayout, QHeaderView, QTreeWidget, QTreeWidgetItem, QVBoxLayout

from . import sessionlog, theme
from .chrome import PanelDialog



class Job:
    """One job. `state`: queued, running, done, failed or canceled."""

    def __init__(self, jid, kind, title, slides, launch, ready=None, wait_text="", open_result=None, cancel=None,
                 steps=None, spec=None):
        self.id, self.kind, self.title, self.slides = jid, kind, title, list(slides)
        self.spec = spec                        # how to ask for it again after a restart (plain data), or None
        self.launch, self.ready, self.wait_text = launch, ready, wait_text
        self.open_result = open_result          # f(job) after it is done: show what it made, or None
        self.cancel_fn = cancel                 # f(): stop it while it runs (default: the worker's cancel)
        self.steps = list(steps or [])          # names of its steps (for workers that count steps)
        self.state = "queued"
        self.waiting = False                    # at the head of the queue, held by ready()
        self.text, self.frac, self.message = "", None, ""
        self.t_submit, self.t_start, self.t_end = time.time(), None, None
        self.worker = None
        self.result = None                      # what the worker's finished / done signal carried

    @property
    def ended(self):
        return self.state in ("done", "failed", "cancelled")

    def slides_text(self):
        n = len(self.slides)
        if n <= 2:
            return ", ".join(self.slides)
        return f"{self.slides[0]} and {n - 1} more"

    def status_text(self, position=None):
        if self.state == "running":
            pct = f"{self.frac * 100:.0f} %" if self.frac is not None else "Running"
            return pct + (f", {self.text}" if self.text else "")
        if self.state == "queued":
            if self.waiting:
                return self.wait_text or "Waiting"
            return "Next" if position == 1 else f"Queued ({position} in line)" if position else "Queued"
        if self.state == "done":
            return "Done"
        if self.state == "cancelled":
            return "Canceled"
        return "Failed" + (f": {self.message}" if self.message else "")

    def time_text(self):
        if self.t_start is None:
            return ""
        return _dur((self.t_end or time.time()) - self.t_start)


def _dur(s):
    s = int(round(s))
    if s < 60:
        return f"{s} s"
    if s < 3600:
        return f"{s // 60} min {s % 60:02d} s"
    return f"{s // 3600} h {s % 3600 // 60:02d} min"


class JobQueue(QObject):
    changed = Signal()                  # a job was added, started, moved on or ended

    def __init__(self, parent=None):
        super().__init__(parent)
        self.jobs = []                  # every job this session, in the order asked for
        self._next_id = 1
        self._hold = QTimer(self, interval=500, timeout=self._next)      # rechecks a held job's ready()
        self._tick = QTimer(self, interval=1000, timeout=self.changed.emit)  # running: the time goes on

    # ---- what there is
    def running(self):
        return next((j for j in self.jobs if j.state == "running"), None)

    def queued(self):
        return [j for j in self.jobs if j.state == "queued"]

    def finished(self):
        return [j for j in self.jobs if j.ended]

    def position(self, job):
        """1 for the next job to start, 2 after it, ...; None if it isn't queued."""
        q = self.queued()
        return q.index(job) + 1 if job in q else None

    def busy(self):
        return self.running() is not None or bool(self.queued())

    def unfinished(self):
        """What to save for the next start: the running job (it starts over) and the queued ones, in order, as
        {"title", "slides", **spec}; jobs without a spec are left out."""
        r = self.running()
        return [dict(j.spec, title=j.title, slides_text=j.slides_text()) for j in ([r] if r else []) + self.queued()
                if j.spec]

    # ---- asking for work
    def submit(self, kind, title, slides, launch, **kw):
        """Queue a job (see the module doc); it starts at once if nothing else is running. Returns the Job."""
        job = Job(self._next_id, kind, title, slides, launch, **kw)
        self._next_id += 1
        self.jobs.append(job)
        ahead = self.running() is not None or len(self.queued()) > 1
        sessionlog.log("job", f"job {job.id} {'queued' if ahead else 'asked for'}: {title}"
                              + (f" ({job.slides_text()})" if job.slides else ""))
        self.changed.emit()
        self._next()                                    # nothing running: it starts now, as before the queue
        return job

    def cancel(self, job):
        """Take a queued job out, or stop a running one (it ends as canceled when its worker has stopped)."""
        if job.state == "queued":
            job.state, job.t_end = "cancelled", time.time()
            sessionlog.log("job", f"job {job.id} taken out of the queue: {job.title}")
            self.changed.emit()
            QTimer.singleShot(0, self._next)
        elif job.state == "running":
            sessionlog.log("job", f"job {job.id} stop asked: {job.title}")
            f = job.cancel_fn or getattr(job.worker, "cancel", None)
            if f is not None:
                f()

    def cancel_queued(self):
        for j in self.queued():
            j.state, j.t_end = "cancelled", time.time()
        sessionlog.log("job", "every queued job taken out")
        self.changed.emit()

    def clear_finished(self):
        self.jobs = [j for j in self.jobs if not j.ended]
        self.changed.emit()

    # ---- the queue's order
    def set_order(self, order):
        """The queued jobs in this order (`order`: queued jobs; any left out keep their place after them). The
        running job is never touched."""
        q = self.queued()
        order = [j for j in order if j in q]
        new = order + [j for j in q if j not in order]
        if new == q:
            return
        slots = [i for i, j in enumerate(self.jobs) if j.state == "queued"]
        for i, j in zip(slots, new):
            self.jobs[i] = j
        for j in new[1:]:
            j.waiting = False                       # only the head can be held by ready()
        sessionlog.log("job", "queue reordered: " + ", ".join(str(j.id) for j in new))
        self.changed.emit()
        QTimer.singleShot(0, self._next)

    def move(self, sel, delta):
        """Move the queued jobs in `sel` one place up (delta -1) or down (+1), keeping their own order."""
        q = self.queued()
        picked = [j for j in q if j in sel]
        if not picked:
            return
        if delta < 0:
            for j in picked:
                i = q.index(j)
                if i > 0 and q[i - 1] not in picked:
                    q[i - 1], q[i] = q[i], q[i - 1]
        else:
            for j in reversed(picked):
                i = q.index(j)
                if i < len(q) - 1 and q[i + 1] not in picked:
                    q[i + 1], q[i] = q[i], q[i + 1]
        self.set_order(q)

    def run_next(self, sel):
        """The queued jobs in `sel` to the head of the queue (they start next, in their own order)."""
        q = self.queued()
        self.set_order([j for j in q if j in sel] + [j for j in q if j not in sel])

    def drop(self, sel, before):
        """The queued jobs in `sel` put just before the queued job `before` (None: at the end)."""
        q = [j for j in self.queued() if j not in sel]
        picked = [j for j in self.queued() if j in sel]
        i = q.index(before) if before in q else len(q)
        self.set_order(q[:i] + picked + q[i:])

    # ---- running them
    def _next(self):
        if self.running() is not None:
            return
        q = self.queued()
        if not q:
            self._hold.stop()
            return
        j = q[0]
        if j.ready is not None and not j.ready():
            if not j.waiting:
                j.waiting = True
                self.changed.emit()
            self._hold.start()
            return
        self._hold.stop()
        j.waiting = False
        j.state, j.t_start = "running", time.time()
        try:
            w = j.launch()
        except Exception as e:
            self._end(j, "failed", str(e))
            return
        if w is None:                                   # it couldn't start (the host has said why)
            self._end(j, "failed", "didn't start")
            return
        j.worker = w
        if hasattr(w, "progress"):
            w.progress.connect(lambda text, f, j=j: self._progress(j, text, f))
        if hasattr(w, "steps"):
            w.steps.connect(lambda names, j=j: setattr(j, "steps", list(names)))
        if hasattr(w, "step"):
            w.step.connect(lambda k, extra, j=j: self._step(j, k, extra))
        for name in ("finished", "done"):
            if hasattr(w, name):
                getattr(w, name).connect(lambda *a, j=j: self._end(j, "done", result=a[0] if a else None))
        w.failed.connect(lambda message, *rest, j=j: self._end(
            j, "cancelled" if message == "Canceled" or (rest and rest[0]) else "failed", message))
        sessionlog.log("job", f"job {j.id} started: {j.title}")
        self._tick.start()
        self.changed.emit()
        w.start()

    def _progress(self, j, text, f):
        j.text, j.frac = text, max(0.0, min(1.0, float(f))) if f >= 0 else None

    def _step(self, j, k, extra):
        """Step k of the job's steps (`extra`: "43 %" within it, or "2/5")."""
        n = max(1, len(j.steps))
        within = 0.0
        e = (extra or "").strip()
        if e.endswith("%"):
            try:
                within = float(e[:-1]) / 100
            except ValueError:
                pass
        j.frac = max(0.0, min(1.0, (k + within) / n))
        name = j.steps[k] if 0 <= k < len(j.steps) else ""
        j.text = name + (f" {e}" if e and not e.endswith("%") else "")

    def _end(self, j, state, message="", result=None):
        if j.ended:
            return
        j.state, j.message, j.t_end, j.result = state, message or "", time.time(), result
        if state == "done":
            j.frac = 1.0
        sessionlog.log("job", f"job {j.id} {state} after {j.time_text()}: {j.title}" + (f" ({message})" if message
                                                                                      and state != "done" else ""))
        if self.running() is None:
            self._tick.stop()
        self.changed.emit()
        QTimer.singleShot(0, self._next)               # after the host's own handlers have tidied up


# ---------------------------------------------------------------- the Jobs window
class JobsWindow(PanelDialog):
    """Jobs > Show jobs…: this session's jobs, newest first: running, queued, finished. Move up, Move down, Run next
    (and dragging) reorder the queued ones; Cancel takes queued jobs out or stops the running one; double-click a
    finished job to see what it made. The same commands are on the right-click menu."""

    def __init__(self, queue, parent=None):
        from .widgets import OneLine, button, data_table, label
        super().__init__(parent, resizable=True)
        self.queue = queue
        self.setWindowTitle("Jobs")
        self.setModal(False)
        self.resize(820, 380)
        v = QVBoxLayout(self.body)
        v.setContentsMargins(14, 4, 14, 14)
        v.setSpacing(8)
        self.count = label("", "dim")
        v.addWidget(self.count)
        self.list = data_table(_JobList(self))
        self.list.setHeaderLabels(["#", "JOB", "SLIDES", "STATUS", "TIME"])
        self.list.setRootIsDecorated(False)
        self.list.setIndentation(0)
        self.list.setAlternatingRowColors(True)
        self.list.setSelectionMode(QTreeWidget.ExtendedSelection)
        hd = self.list.header()
        hd.setStretchLastSection(False)
        hd.setSectionResizeMode(0, QHeaderView.Fixed)
        hd.resizeSection(0, 38)
        hd.setSectionResizeMode(1, QHeaderView.Stretch)
        for i, width in ((2, 132), (3, 210), (4, 84)):
            hd.setSectionResizeMode(i, QHeaderView.Interactive)
            hd.resizeSection(i, width)
        self.list.itemSelectionChanged.connect(self._sync)
        self.list.itemDoubleClicked.connect(lambda it, _c: self._open(it.data(0, Qt.UserRole)))
        self.list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self._context_menu)
        v.addWidget(self.list, 1)
        self.detail = OneLine("dim")
        v.addWidget(self.detail)
        row = QHBoxLayout()
        row.setSpacing(6)
        self.b_cancel = button("Cancel")
        self.b_cancel.setToolTip("Cancel\nTake queued jobs out, or stop the running one")
        self.b_cancel.clicked.connect(self._cancel)
        self.b_clear = button("Clear finished")
        self.b_clear.clicked.connect(queue.clear_finished)
        self.b_clear.setToolTip("Clear finished\nTakes finished jobs off the list")
        self.b_up = button("Move up")
        self.b_up.setToolTip("Move up\nEarlier in the queue")
        self.b_up.clicked.connect(lambda: queue.move(self._selected(), -1))
        self.b_down = button("Move down")
        self.b_down.setToolTip("Move down\nLater in the queue")
        self.b_down.clicked.connect(lambda: queue.move(self._selected(), 1))
        self.b_next = button("Run next")
        self.b_next.setToolTip("Run next\nStart these when the running job ends")
        self.b_next.clicked.connect(lambda: queue.run_next(self._selected()))
        for b in (self.b_up, self.b_down, self.b_next):
            row.addWidget(b)
        row.addSpacing(10)
        row.addWidget(self.b_cancel)
        row.addWidget(self.b_clear)
        self.b_open = button("Open result")
        self.b_open.clicked.connect(lambda: self._open(next(iter(self._selected()), None)))
        self.b_open.setToolTip("Open result\nSelect one finished job")
        row.addWidget(self.b_open)
        row.addStretch()
        close = button("Close", primary=True)
        close.clicked.connect(self.close)
        row.addWidget(close)
        v.addLayout(row)
        queue.changed.connect(self.refresh)
        self.refresh()

    def _selected(self):
        return [it.data(0, Qt.UserRole) for it in self.list.selectedItems()]

    def refresh(self):
        if not self.isVisible() and self.list.topLevelItemCount():
            return
        keep = {j.id for j in self._selected()}
        q = self.queue
        order = ([j for j in [q.running()] if j is not None] + q.queued() +
                 sorted(q.finished(), key=lambda j: -(j.t_end or 0)))
        self.list.blockSignals(True)
        self.list.clear()
        for j in order:
            it = QTreeWidgetItem([str(j.id), j.title, j.slides_text(), j.status_text(q.position(j)), j.time_text()])
            it.setData(0, Qt.UserRole, j)
            it.setToolTip(1, j.title)
            it.setToolTip(2, "\n".join(j.slides))
            it.setToolTip(3, j.message or j.status_text(q.position(j)))
            # (not the accent color for running: DIVA's accent is red, and read as a failure here)
            if j.state == "running":
                it.setForeground(3, QColor(theme.TEXT))
            elif j.state == "done":
                it.setForeground(3, QColor(theme.OK))
            elif j.state == "failed":
                it.setForeground(3, QColor(theme.ERROR))
            elif j.state in ("queued", "cancelled"):
                it.setForeground(3, QColor(theme.TEXT_FAINT if j.state == "cancelled" else theme.TEXT_DIM))
            self.list.addTopLevelItem(it)
            it.setSelected(j.id in keep)
        self.list.blockSignals(False)
        n_q = len(q.queued())
        n_f = len(q.finished())
        parts = (["1 running"] if q.running() is not None else []) + ([f"{n_q} queued"] if n_q else []) + \
                ([f"{n_f} finished"] if n_f else [])
        self.count.setText(", ".join(parts) if parts else "No jobs this session")
        self._sync()

    def _sync(self):
        sel = self._selected()
        q = self.queue.queued()
        picked = [q.index(j) for j in sel if j in q]
        self.b_up.setEnabled(any(i > 0 for i in picked) and picked != list(range(len(picked))))
        self.b_down.setEnabled(bool(picked) and picked != list(range(len(q) - len(picked), len(q))))
        self.b_next.setEnabled(bool(picked) and picked != list(range(len(picked))))
        self.b_cancel.setEnabled(any(not j.ended for j in sel))
        self.b_clear.setEnabled(bool(self.queue.finished()))
        self.b_open.setEnabled(len(sel) == 1 and sel[0].state == "done" and sel[0].open_result is not None)
        job = sel[0] if len(sel) == 1 else self.queue.running()
        next_job = self.queue.queued()[:1]
        current = f"{job.title}: {job.status_text(self.queue.position(job))}" if job else ""
        following = f"Next: {next_job[0].title}" if next_job else ""
        self.detail.setText("  |  ".join(s for s in (current, following) if s))

    def _context_menu(self, pos):
        from .widgets import _menu
        it = self.list.itemAt(pos)
        if it is None:
            return
        if not it.isSelected():
            self.list.clearSelection()
            it.setSelected(True)
        self._sync()
        sel = self._selected()
        entries = [("Run next", lambda: self.queue.run_next(sel), self.b_next.isEnabled()),
                   ("Move up", lambda: self.queue.move(sel, -1), self.b_up.isEnabled()),
                   ("Move down", lambda: self.queue.move(sel, 1), self.b_down.isEnabled()), None,
                   ("Cancel", self._cancel, self.b_cancel.isEnabled())]
        j = it.data(0, Qt.UserRole)
        if j is not None and j.state == "done" and j.open_result is not None:
            entries += [None, ("Show result", lambda: self._open(j))]
        _menu(self.list, entries, lambda *_: None).exec(self.list.viewport().mapToGlobal(pos))

    def _cancel(self):
        for j in self._selected():
            self.queue.cancel(j)

    def _open(self, j):
        if j is not None and j.state == "done" and j.open_result is not None:
            j.open_result(j)

    def showEvent(self, e):
        super().showEvent(e)
        self.refresh()


class _JobList(QTreeWidget):
    """The Jobs window's list: queued jobs can be dragged to a new place in the queue (the window redraws the list
    from the queue, so the drop only tells the queue)."""

    def __init__(self, window):
        super().__init__()
        self.window_ = window
        self.setDragEnabled(True)
        self.setAcceptDrops(True)
        self.setDropIndicatorShown(True)
        self.setDragDropMode(QTreeWidget.InternalMove)

    def startDrag(self, actions):
        if any(j.state == "queued" for j in self.window_._selected()):
            super().startDrag(actions)

    def dragMoveEvent(self, e):
        super().dragMoveEvent(e)
        it = self.itemAt(e.position().toPoint())
        j = it.data(0, Qt.UserRole) if it is not None else None
        if j is not None and j.state != "queued":
            e.ignore()

    def dropEvent(self, e):
        q = self.window_.queue
        sel = [j for j in self.window_._selected() if j.state == "queued"]
        it = self.itemAt(e.position().toPoint())
        target = it.data(0, Qt.UserRole) if it is not None else None
        e.setDropAction(Qt.IgnoreAction)
        e.accept()                                  # the list itself never moves rows: the queue does
        if not sel:
            return
        if target is not None and target.state == "queued":
            r = self.visualItemRect(it)
            below = e.position().toPoint().y() > r.center().y()
            qq = q.queued()
            if below:
                i = qq.index(target) + 1
                target = qq[i] if i < len(qq) else None
                while target is not None and target in sel:
                    i += 1
                    target = qq[i] if i < len(qq) else None
            q.drop(sel, target)
        elif target is None:
            q.drop(sel, None)


def menu_entries(queue, show_window):
    """The Jobs menu: the running job, the queue (up to 6), the last finished ones (up to 5), then the commands.
    [(text, f, enabled)] or None for a line. (Quantify and Analysis runs are in the Analysis menu, the export
    history in File > Export.)"""
    out = []
    r = queue.running()
    q = queue.queued()
    fin = sorted(queue.finished(), key=lambda j: -(j.t_end or 0))[:5]
    if r is not None:
        out.append((f"{r.title}: {r.status_text()}", show_window, True))
    for j in q[:6]:
        out.append((f"{j.title}: {j.status_text(queue.position(j))}", show_window, True))
    if len(q) > 6:
        out.append((f"and {len(q) - 6} more queued", show_window, True))
    if fin:
        if out:
            out.append(None)
        for j in fin:
            out.append((f"{j.title}: {j.status_text()}", show_window, True))
    if not out:
        out.append(("No jobs yet", None, False))
    out += [None, ("Show jobs…\tCtrl+J", show_window, True),
            ("Cancel queued jobs", queue.cancel_queued, bool(q))]
    return out
