"""Checks: Python's garbage collection runs only on the interface thread (workbench.app.MainThreadGC):
automatic collection is off, every collection while a slide opens, tiles stream and the view zooms
happens on the main thread, the timer does collect, and memory from reference cycles is freed."""
import gc
import sys
import threading
import time
sys.path.insert(0, sys.argv[1])
import os as _os  # noqa: E402
import tempfile as _tempfile  # noqa: E402
if not _os.environ.get("DIVA_DATA"):               # never the person's own data (Documents/DIVA)
    _os.environ["DIVA_DATA"] = _tempfile.mkdtemp(prefix="diva_gcthread_")
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from workbench import theme
from workbench.app import MainWindow
app = QApplication([]); theme.apply(app)
win = MainWindow(); win.resize(1600, 960); win.show(); QTest.qWaitForWindowExposed(win); QTest.qWait(300)
res = []
guard = win.gc_guard
res.append(("automatic collection is off", not gc.isenabled(), gc.isenabled()))
res.append(("one guard per process", MainWindow().gc_guard is guard, ""))

threads = []
gc.callbacks.append(lambda phase, info: threads.append(threading.current_thread().name) if phase == "start" else None)
from _start import open_samples; open_samples(win, ("CMU-1.svs", "CMU-3.svs"))
for i in range(40):
    win.viewer.zoom_by(1.06 if (i // 10) % 2 == 0 else 1 / 1.06)
    QTest.qWait(60)


class Node:                                     # reference cycles made on worker threads
    def __init__(self):
        self.me = self


def make_cycles():
    for _ in range(20000):
        Node()


ws = [threading.Thread(target=make_cycles, name=f"worker{i}") for i in range(3)]
for w in ws:
    w.start()
for w in ws:
    w.join()
QTest.qWait(2500)
main = threading.main_thread().name
off = [t for t in threads if t != main]
res.append(("collections happened", len(threads) > 0 and guard.runs[0] > 0, f"{len(threads)} collections, guard runs {guard.runs}"))
res.append(("every collection on the interface thread", not off, f"off-thread: {off[:5]}"))
left = sum(isinstance(o, Node) for o in gc.get_objects())
res.append(("cycles made on workers are freed", left < 2000, f"{left} Node cycles left"))

for name, ok, info in res:
    print(("PASS " if ok else "FAIL ") + name, "|", info)
app.quit()
