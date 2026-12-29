"""The job queue (Jobs menu; jobs.py): one job at a time in the order asked for; a job's place in the queue; a held
job (ready() False) waiting at the head; canceling a queued job (it never starts) and the running one; failures; the
Jobs menu and window; the status row's job line; Ctrl+J; embeddings asked for while a job runs wait their turn; the
slide list's Run entry; the queue saved across restarts (Queue again / Discard); reordering (Move up / down, Run next, drop; the Jobs window's buttons). Stand-in workers (no real computing). About 10 s.
argv: project root."""
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, sys.argv[1])
os.environ["DIVA_DATA"] = str(Path(tempfile.mkdtemp(prefix="diva_jobs_")))     # never Documents/DIVA
from PySide6.QtCore import QEventLoop, QObject, QTimer, Signal  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from workbench import jobs, theme  # noqa: E402
from leave import leave  # noqa: E402

res = []


def check(name, ok, info=""):
    res.append((name, bool(ok), info))


def wait(ms):
    loop = QEventLoop(); QTimer.singleShot(max(0, int(ms)), loop.quit); loop.exec()


def wait_for(cond, limit=5.0):
    t0 = time.time()
    while time.time() - t0 < limit:
        if cond():
            return True
        wait(20)
    return cond()


app = QApplication.instance() or QApplication([]); theme.apply(app)
started = []


class Fake(QObject):
    """A stand-in worker: reports half-way, then finishes (or fails) after `ms`."""
    progress = Signal(str, float)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, name, ms=150, fail=None):
        super().__init__()
        self.name, self.ms, self.fail, self.cancelled = name, ms, fail, False

    def start(self):
        started.append(self.name)
        QTimer.singleShot(self.ms // 2, lambda: self.progress.emit("half way", 0.5))
        QTimer.singleShot(self.ms, lambda: self.failed.emit(self.fail) if self.fail else self.finished.emit({}))

    def cancel(self):
        self.cancelled = True
        QTimer.singleShot(0, lambda: self.failed.emit("Canceled"))


# ---- the queue on its own
q = jobs.JobQueue()
a = q.submit("run", "A", ["s1"], lambda: Fake("A", 300))
b = q.submit("run", "B", ["s2"], lambda: Fake("B"))
c = q.submit("run", "C", ["s3"], lambda: Fake("C"))
wait_for(lambda: a.state == "running", 2)
check("one job at a time: the first runs, the others wait in order",
      a.state == "running" and b.state == c.state == "queued" and q.position(b) == 1 and q.position(c) == 2
      and started == ["A"], (a.state, b.state, c.state, started))
check("... a job's place: Next, then '2 in line'",
      b.status_text(q.position(b)) == "Next" and "2 in line" in c.status_text(q.position(c)))
wait_for(lambda: a.frac == 0.5, 2)
check("... the running job's progress shows (50 %, what it is doing)", a.status_text().startswith("50 %")
      and "half way" in a.status_text(), a.status_text())
q.cancel(b)
wait_for(lambda: c.state == "done", 4)
check("canceling a queued job: it never starts; the rest run in order to the end",
      started == ["A", "C"] and a.state == "done" and b.state == "cancelled" and c.state == "done", started)

started.clear()
gate = [False]
h = q.submit("run", "Held", [], lambda: Fake("Held"), ready=lambda: gate[0], wait_text="Waiting for training to end")
wait(700)
check("a job whose ready() is False waits at the head (says why), and starts once it is True",
      h.state == "queued" and h.waiting and h.status_text(1) == "Waiting for training to end" and not started)
gate[0] = True
wait_for(lambda: h.state == "done", 3)
check("... (it started)", started == ["Held"] and h.state == "done", started)

r = q.submit("run", "Long", [], lambda: Fake("Long", 5000))
wait_for(lambda: r.state == "running", 2)
q.cancel(r)
wait_for(lambda: r.ended, 2)
f = q.submit("run", "Bad", [], lambda: Fake("Bad", 50, fail="out of memory"))
wait_for(lambda: f.ended, 2)
boom = q.submit("run", "Boom", [], lambda: 1 / 0)
wait_for(lambda: boom.ended, 2)
check("stopping the running job ends it Canceled; a failure keeps its message; a launch that raises fails",
      r.state == "cancelled" and f.state == "failed" and f.status_text() == "Failed: out of memory"
      and boom.state == "failed", (r.state, f.status_text(), boom.state))
q.clear_finished()
check("Clear finished empties the list (nothing was running or queued)", q.jobs == [])

# ---- reordering the queue
started.clear()
run = q.submit("run", "R", [], lambda: Fake("R", 600))
j1, j2, j3, j4 = (q.submit("run", n, [], lambda n=n: Fake(n, 60)) for n in ("J1", "J2", "J3", "J4"))
wait_for(lambda: run.state == "running", 2)
names = lambda: [j.title for j in q.queued()]
q.move([j3], -1)
check("Move up: one place earlier", names() == ["J1", "J3", "J2", "J4"], names())
q.move([j1], 1)
q.move([j4], 1)
check("Move down: one place later; the last stays last", names() == ["J3", "J1", "J2", "J4"], names())
q.run_next([j2, j4])
check("Run next: to the head, in their own order", names() == ["J2", "J4", "J3", "J1"], names())
q.drop([j2], j1)
check("drop: just before the target", names() == ["J4", "J3", "J2", "J1"], names())
q.drop([j4], None)
check("... none: at the end", names() == ["J3", "J2", "J1", "J4"] and run.state == "running", names())
wait_for(lambda: j4.state == "done", 5)
check("the jobs then run in the new order; the running one was never touched",
      started == ["R", "J3", "J2", "J1", "J4"], started)
started.clear()
gate2 = [False]
hh = q.submit("run", "H2", [], lambda: Fake("H2", 60), ready=lambda: gate2[0], wait_text="held")
ok = q.submit("run", "OK", [], lambda: Fake("OK", 60))
wait(700)
q.run_next([ok])
wait_for(lambda: ok.state == "done", 3)
check("a job moved ahead of a held one starts at once; the held one waits on",
      ok.state == "done" and hh.state == "queued" and started == ["OK"], (started, hh.state))
gate2[0] = True
wait_for(lambda: hh.state == "done", 3)
q.clear_finished()

# ---- the Jobs window's reorder buttons
started.clear()
run = q.submit("run", "R", [], lambda: Fake("R", 3000))
k1, k2, k3 = (q.submit("run", n, [], lambda n=n: Fake(n, 60)) for n in ("K1", "K2", "K3"))
wait_for(lambda: run.state == "running", 2)
jw = jobs.JobsWindow(q); jw.show(); wait(100)
row = lambda j: next(i for i in range(jw.list.topLevelItemCount()) if jw.list.topLevelItem(i).data(0, 0x0100) is j)
jw.list.topLevelItem(row(run)).setSelected(True)
check("Jobs window: the running job selected, the reorder buttons are grayed",
      not (jw.b_up.isEnabled() or jw.b_down.isEnabled() or jw.b_next.isEnabled()))
jw.list.clearSelection(); jw.list.topLevelItem(row(k3)).setSelected(True)
check("... the last queued one: Move up and Run next, not Move down",
      jw.b_up.isEnabled() and jw.b_next.isEnabled() and not jw.b_down.isEnabled())
jw.list.clearSelection(); jw.list.topLevelItem(row(k2)).setSelected(True)
jw.b_next.click(); wait(50)
check("... Run next puts it first, the list follows and it stays selected",
      names() == ["K2", "K1", "K3"] and jw.list.topLevelItem(1).data(0, 0x0100) is k2 and jw._selected() == [k2],
      names())
# dragging rows: the drop events the list gets at the end of a drag (the drag itself is Windows' own loop)
from PySide6.QtCore import QMimeData, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QDragMoveEvent, QDropEvent  # noqa: E402


def at(j, part):
    """A point on job j's row: its upper or lower quarter."""
    r = jw.list.visualItemRect(jw.list.topLevelItem(row(j)))
    return QPointF(r.center().x(), r.top() + r.height() * (0.25 if part == "upper" else 0.75))


def drag(js, point):
    jw.list.clearSelection()
    for j in js:
        jw.list.topLevelItem(row(j)).setSelected(True)
    ev = QDropEvent(point, Qt.MoveAction, QMimeData(), Qt.LeftButton, Qt.NoModifier)
    jw.list.dropEvent(ev)
    wait(50)
    return ev


drag([k3], at(k2, "upper"))
check("drag: dropped on a queued row's upper half goes just before it",
      names() == ["K3", "K2", "K1"] and [jw.list.topLevelItem(i).data(0, 0x0100).title
                                          for i in range(1, 4)] == ["K3", "K2", "K1"], names())
drag([k3], at(k1, "lower"))
check("... on its lower half, just after it", names() == ["K2", "K1", "K3"], names())
drag([k2, k1], at(k3, "lower"))
check("... two at once keep their own order", names() == ["K3", "K2", "K1"], names())
last = jw.list.visualItemRect(jw.list.topLevelItem(jw.list.topLevelItemCount() - 1))
ev = drag([k3], QPointF(last.center().x(), last.bottom() + 30))
check("... below the last row: at the end; the rows themselves are never moved by the list (the queue is)",
      names() == ["K2", "K1", "K3"] and ev.dropAction() == Qt.IgnoreAction
      and jw.list.topLevelItemCount() == 4, names())
drag([k3], at(run, "upper"))
check("... on the running job: nothing changes", names() == ["K2", "K1", "K3"] and run.state == "running",
      names())
mv = QDragMoveEvent(at(run, "upper").toPoint(), Qt.MoveAction, QMimeData(), Qt.LeftButton, Qt.NoModifier)
jw.list.dragMoveEvent(mv)
check("... and the pointer over it says no drop", not mv.isAccepted())
drag([run], at(k1, "upper"))
check("... dragging the running job moves nothing", names() == ["K2", "K1", "K3"] and run.state == "running")
q.cancel(run)
wait_for(lambda: k3.state == "done", 4)
jw.close()
q.clear_finished()

# ---- in the app
from workbench.app import MainWindow  # noqa: E402

win = MainWindow(); win.resize(1300, 850); win.show(); QTest.qWaitForWindowExposed(win); wait(300)
from PySide6.QtWidgets import QMenuBar  # noqa: E402
mb = win.menuWidget().findChild(QMenuBar)      # (not win.menuBar(): that would replace DIVA's own row)
titles = [act.text() for act in mb.actions()]
view = next(act.menu() for act in mb.actions() if act.text() == "View")
check("menu row: View, Analysis, Jobs; Analysis runs… in the Analysis menu",
      titles.index("Analysis") == titles.index("View") + 1 and titles.index("Jobs") == titles.index("Analysis") + 1
      and not any("Analysis runs" in x.text() for x in view.actions()), titles)
win._fill_analysis_menu()
check("... Analysis: Analyze…, Analysis runs…",
      [x.text() for x in win.analysis_menu.actions() if not x.isSeparator()][-1] == "Analysis runs…",
      [x.text() for x in win.analysis_menu.actions()])
win._fill_jobs_menu()
texts = [x.text() for x in win.jobs_menu.actions() if not x.isSeparator()]
check("... Jobs with nothing asked for: 'No jobs yet' (grayed), Show jobs…, Cancel queued jobs (grayed), nothing else",
      texts[0] == "No jobs yet" and not win.jobs_menu.actions()[0].isEnabled()
      and any(t.startswith("Show jobs") for t in texts) and texts[-1] == "Cancel queued jobs", texts)
said = []
win.notify = lambda text, *a: said.append(text)
busy = win.queue_job("align", "Align 2 slides", ["x.svs", "y.svs"], lambda: Fake("busy", 1500))
wait_for(lambda: busy.state == "running", 2)
wait(100)
check("status row: the running job, with its progress", win.st_jobs.isVisible() and "Align 2 slides" in
      win.st_jobs.text(), win.st_jobs.text())
win.make_embeddings([], "coarse")
emb = win.jobs.jobs[-1]
wait(200)
check("embeddings asked for while a job runs: queued (not refused), said so, nothing started yet",
      emb.kind == "embed" and emb.state == "queued" and win.pca_job is None and said
      and said[-1].startswith("Queued: Embeddings") and "1 queued" in win.st_jobs.text(), (said, win.st_jobs.text()))
win._fill_jobs_menu()
texts = [x.text() for x in win.jobs_menu.actions() if not x.isSeparator()]
check("... the Jobs menu lists the running job and the queued one",
      texts[0].startswith("Align 2 slides:") and texts[1].startswith("Embeddings for 0 slides: Next"), texts[:3])
QTest.keyClick(win, "j", modifier=__import__("PySide6.QtCore", fromlist=["Qt"]).Qt.ControlModifier)
wait(200)
w = win.jobs_window
check("Ctrl+J opens the Jobs window: running first, then queued", w is not None and w.isVisible()
      and w.list.topLevelItemCount() == 2 and w.list.topLevelItem(0).text(1) == "Align 2 slides"
      and w.list.topLevelItem(1).text(3) == "Next", [w.list.topLevelItem(i).text(3) for i in
                                                     range(w.list.topLevelItemCount())] if w else None)
w.list.topLevelItem(1).setSelected(True)
w.b_cancel.click()
wait_for(lambda: busy.ended, 3)
wait(200)
check("... Cancel there takes the queued job out: it never starts; the status line goes when nothing is left",
      emb.state == "cancelled" and win.pca_job is None and not win.st_jobs.isVisible() and busy.state == "done")
w.close()
from workbench import chrome  # noqa: E402
asked = []
orig_ask = chrome.ask
chrome.ask = lambda *a, **k: (asked.append(a[2]), False)[1]       # answer "Cancel"
long_job = win.queue_job("run", "Run 'Tumor' on x.svs", ["x.svs"], lambda: Fake("long", 4000))
wait_for(lambda: long_job.state == "running", 2)
win.close()
wait(100)
check("quitting with a job running asks first; Cancel keeps DIVA open",
      win.isVisible() and asked and "is running" in asked[-1], asked)
chrome.ask = orig_ask
win.jobs.cancel(long_job)
wait_for(lambda: long_job.ended, 2)
entries = win.analyses([object()])
check("Analyze… with no saved models: only the ready-made analyses",
      [e["name"] for e in entries] == ["Find tissue", "Find nuclei", "Quantify"], [e["name"] for e in entries])

# ---- the queue across restarts
import json  # noqa: E402


def saved_jobs():
    win._store.flush()
    row = win._store.db.execute("SELECT value FROM meta WHERE key='jobs'").fetchone()
    return json.loads(row[0]) if row and row[0] else []


check("nothing left from last time on a new database: no offer, saving is on", win._left_jobs == []
      and win._jobs_saved is not None)
spec = {"how": "embed", "slides": [], "scale": "coarse", "mask": [None, None]}
busy = win.queue_job("align", "Busy", [], lambda: Fake("busy", 3000), spec=dict(spec, title_hint=1))
plain = win.queue_job("run", "No spec", [], lambda: Fake("plain", 50))
later = win.queue_job("embed", "Later", ["a.svs"], lambda: Fake("later", 50), spec=dict(spec, scale="fine"))
wait_for(lambda: busy.state == "running", 2)
wait(100)
got = saved_jobs()
check("the unfinished jobs are saved in the database as they change: running first, then queued; jobs "
      "without a spec left out", [x["title"] for x in got] == ["Busy", "Later"] and got[1]["scale"] == "fine"
      and got[1]["slides_text"] == "a.svs", got)
win.jobs.run_next([plain])
wait(100)
check("... and again after a reorder (the order kept)", [x["title"] for x in saved_jobs()] == ["Busy", "Later"])
win.jobs.cancel(later)
wait(100)
check("... a canceled job is no longer saved", [x["title"] for x in saved_jobs()] == ["Busy"], saved_jobs())
win.jobs.cancel(busy)
wait_for(lambda: busy.ended and plain.ended, 3)
wait(100)
check("... nothing unfinished: nothing saved", saved_jobs() == [], saved_jobs())

# as after a restart: two jobs left, one of them on a slide that is gone
said.clear()
win._left_jobs = [dict(spec, title="Embeddings for 0 slides", mask=[None, "Tumor"]),
                  dict(spec, title="Gone", slides=["no-such-slide"])]
win._jobs_saved = None
win.queue_job("run", "Asked before the offer", [], lambda: Fake("early", 2000), spec=dict(spec))
wait(100)
check("before the offer is answered, the saved jobs aren't overwritten", saved_jobs() == [])
n0 = len(win.jobs.jobs)
win.offer_left_jobs(answer=True)
new = win.jobs.jobs[n0:]
check("Queue again: each job asked for again with what was chosen then (Explore's Tissue / Inside included)",
      len(new) == 1 and new[0].kind == "embed" and new[0].spec["mask"] == [None, "Tumor"], [j.spec for j in new])
check("... one whose slide is gone is left out, and said so", any("Couldn't queue again: Gone" in t for t in said),
      said)
wait(100)
check("... the queue is saved again from then on", [x["title"] for x in saved_jobs()][:2] ==
      ["Asked before the offer", "Embeddings for 0 slides"], saved_jobs())
win.jobs.cancel_queued()
for j in list(win.jobs.jobs):
    win.jobs.cancel(j)
wait_for(lambda: not win.jobs.busy(), 4)
win._left_jobs = [dict(spec, title="Old")]
win.offer_left_jobs(answer=False)
wait(100)
check("Discard: nothing queued, nothing left saved", not win.jobs.queued() and saved_jobs() == [])
mask_was = win.tools.explore.mask_choice
win.tools.explore.mask_choice = lambda: (None, "Stroma")
win.make_embeddings([], "coarse")
emb2 = win.jobs.jobs[-1]
win.tools.explore.mask_choice = lambda: (None, "Changed later")
check("a queued Explore job keeps the Tissue / Inside chosen at the click", emb2.spec["mask"] == [None, "Stroma"],
      emb2.spec)
win.tools.explore.mask_choice = mask_was
wait_for(lambda: not win.jobs.busy(), 6)

for n, ok, info in res:
    print(("PASS " if ok else "FAIL ") + n + (f"  [{info}]" if info not in ("", None) else ""))
print(f"{sum(ok for _, ok, _ in res)}/{len(res)} passed")
sys.stdout.flush()
leave(0)
