"""The job queue across a real restart: DIVA started several times in turn on one data folder, each start its own
process. Quitting with jobs running and queued (the quit question answered Quit; the running job stopped on the way
out by Align's shutdown, before the database closes), then starting again: Jobs left from last time lists them,
Queue again asks for each again; a start that ends without quitting (killed) keeps what was queued too; Discard
leaves nothing for the next start. Stand-in workers; the jobs queued again are real (embeddings for no slides).
About 35 s.
argv: project root."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = sys.argv[1]
PHASE = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] in ("a", "b", "c", "d") else None

if PHASE is None:
    # the driver: one data folder, four starts
    env = dict(os.environ, PYTHONIOENCODING="utf-8",
               DIVA_DATA=str(Path(tempfile.mkdtemp(prefix="diva_restart_"))))     # never Documents/DIVA
    lines = []
    for ph in "abcd":
        p = subprocess.run([sys.executable, __file__, ROOT, ph], capture_output=True, text=True, encoding="utf-8",
                           errors="replace", env=env, cwd=ROOT, timeout=300)
        out = (p.stdout + p.stderr).splitlines()
        lines += [l for l in out if l.startswith(("PASS", "FAIL"))]
        if p.returncode not in (0, 3) or any("Traceback" in l for l in out):
            lines.append(f"FAIL start {ph} ended badly (exit {p.returncode})  [{' | '.join(out[-6:])}]")
    for l in lines:
        print(l)
    print(f"{sum(l.startswith('PASS') for l in lines)}/{len(lines)} passed")
    sys.exit(0)

sys.path.insert(0, ROOT)
import time  # noqa: E402

from PySide6.QtCore import QEventLoop, QObject, QTimer, Signal  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from workbench import chrome, theme  # noqa: E402
from workbench.app import MainWindow  # noqa: E402
from leave import leave  # noqa: E402


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + f"[{PHASE}] {name}" + (f"  [{info}]" if info not in ("", None) else ""))
    sys.stdout.flush()


def wait(ms):
    loop = QEventLoop(); QTimer.singleShot(max(0, int(ms)), loop.quit); loop.exec()


def wait_for(cond, limit=5.0):
    t0 = time.time()
    while time.time() - t0 < limit:
        if cond():
            return True
        wait(20)
    return cond()


class Fake(QObject):
    """A stand-in worker that runs until stopped; stopping ends it at once (the worst case for saving on the way
    out: the queue hears of it while DIVA is quitting)."""
    progress = Signal(str, float)
    finished = Signal(object)
    failed = Signal(str)

    def start(self):
        pass

    def cancel(self):
        self.failed.emit("Canceled")


asked = []


def answer(value):
    chrome.ask = lambda *a, **k: (asked.append((a[1], a[2])), value)[1]


app = QApplication.instance() or QApplication([]); theme.apply(app)
spec = {"how": "embed", "slides": [], "mask": [None, None]}
answer(PHASE != "c")                                       # Quit / Queue again; c: Discard

win = MainWindow(); win.resize(1200, 800); win.show(); QTest.qWaitForWindowExposed(win)
wait(1500)                                                 # the offer comes 0.8 s after the window
offers = [t for t in asked if t[0] == "Jobs left from last time"]

if PHASE == "a":
    check("a new data folder: nothing offered", not offers, asked)
    busy = win.queue_job("embed", "Running job", [], lambda: Fake(), spec=dict(spec, scale="coarse"))
    win.queue_job("embed", "Queued job", [], lambda: Fake(), spec=dict(spec, scale="fine", mask=[None, "Tumor"]))
    wait_for(lambda: busy.state == "running", 2)

    class Stand:                                           # Align's shutdown (run on the way out, before the
        thread = None                                      # database closes) stops the running job
        cancel = staticmethod(lambda: win.jobs.cancel(busy))
    win.align.job, win.align._export = Stand(), None
    QTimer.singleShot(200, win.close)
    app.exec()
    check("quitting with jobs running and queued asked first, and Quit quit",
          any(t[0] == "Quit DIVA" for t in asked) and not win.isVisible(), asked)
    leave(0)

if PHASE == "b":
    text = offers[0][1] if offers else ""
    check("started again: Jobs left from last time lists the running job, then the queued one",
          len(offers) == 1 and "2 jobs were left" in text and text.index("Running job") < text.index("Queued job"),
          offers)
    got = [j for j in win.jobs.jobs if j.kind == "embed"]
    check("... Queue again asks for both again, in order, with what was chosen then",
          [j.spec.get("scale") for j in got] == ["coarse", "fine"] and got[1].spec["mask"] == [None, "Tumor"],
          [j.spec for j in got])
    wait_for(lambda: not win.jobs.busy(), 20)
    check("... and they run in turn (embeddings for no slides: they end at once)", all(j.ended for j in got),
          [(j.state, j.message) for j in got])
    win.queue_job("embed", "Held job", [], lambda: Fake(), spec=dict(spec, scale="coarse"),
                  ready=lambda: False, wait_text="held")
    wait(300)
    leave(3)                                            # killed: no quit question, no shutdown

if PHASE == "c":
    text = offers[0][1] if offers else ""
    check("after a start that was killed: what was queued is offered", len(offers) == 1 and "Held job" in text
          and "1 job was left" in text, offers)
    check("... Discard: nothing queued", not win.jobs.queued() and win.jobs.running() is None)
    QTimer.singleShot(200, win.close)
    app.exec()                                             # quit as usual (the database closed on the way out)
    leave(0)

if PHASE == "d":
    check("after Discard: nothing offered at the next start", not offers, asked)
    leave(0)
