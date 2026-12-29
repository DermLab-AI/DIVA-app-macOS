"""Checks: the frame-rate readout at the right end of the bottom row (GPU layer frames; viewer paints
without the GPU layer), idle when nothing moves, at most one update a second, no cost per frame."""
import sys
import time
sys.path.insert(0, sys.argv[1])
import os as _os  # noqa: E402
import tempfile as _tempfile  # noqa: E402
if not _os.environ.get("DIVA_DATA"):               # never the person's own data (Documents/DIVA)
    _os.environ["DIVA_DATA"] = _tempfile.mkdtemp(prefix="diva_fps_")
from PySide6.QtCore import QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from workbench import theme
from workbench.app import MainWindow
app = QApplication([]); theme.apply(app)
win = MainWindow(); win.resize(1600, 960); win.show(); QTest.qWaitForWindowExposed(win); QTest.qWait(300)
from _start import open_samples; open_samples(win, ("CMU-1.svs",))
res = []
v = win.viewer
lab = win.st_fps

res.append(("readout in the bottom row, right of the messages",
            lab.isVisible() and lab.mapTo(win, lab.rect().topLeft()).x() > win.st_msg.mapTo(win, win.st_msg.rect().topLeft()).x(),
            lab.geometry()))
for _ in range(16):                                 # still view: once the tiles have streamed in, no frames
    QTest.qWait(500)
    if lab.text() == "idle":
        break
res.append(("idle when nothing moves", lab.text() == "idle", lab.text()))

texts = []
lab_set = lab.setText
lab.setText = lambda t: (texts.append(t), lab_set(t))
t_texts = time.perf_counter()
# zoom in and out continuously for about 3 s
state = {"i": 0}
def step():
    state["i"] += 1
    v.zoom_by(1.03 if (state["i"] // 40) % 2 == 0 else 1 / 1.03)
t = QTimer(interval=15, timeout=step); t.start()
n0, t0 = v.frames_drawn(), time.perf_counter()
QTest.qWait(3200)
n1, t1 = v.frames_drawn(), time.perf_counter()
measured = (n1 - n0) / (t1 - t0)
shown = lab.text()
t.stop()
num = int(shown.split()[0]) if shown.endswith("fps") else -1
res.append(("shows frames per second while zooming", num >= 5, f"{shown} (counted {measured:.1f}/s, gpu={v.gpu_active()})"))
res.append(("matches the frames actually drawn", abs(num - measured) <= max(3, 0.25 * measured), f"{num} vs {measured:.1f}"))
for _ in range(16):
    QTest.qWait(500)
    if lab.text() == "idle":
        break
res.append(("back to idle after zooming stops", lab.text() == "idle", lab.text()))
secs = time.perf_counter() - t_texts
res.append(("label set at most once a second", len(texts) <= secs + 1, f"{len(texts)} changes in {secs:.1f} s: {texts}"))

# without the GPU layer the viewer's own paints are counted
p0 = v.frames_drawn()
real = v.gpu_active
v.gpu_active = lambda: False
try:
    p_cpu = v.frames_drawn()
    res.append(("CPU fallback counts viewer paints", p_cpu == getattr(v, "paints", 0), (p0, p_cpu)))
finally:
    v.gpu_active = real

# the per-frame cost: one counter in drawBackground (time the readout's own work instead)
t0 = time.perf_counter()
for _ in range(1000):
    win._show_fps()
per = (time.perf_counter() - t0) / 1000 * 1e6
res.append(("readout update is cheap (once a second)", per < 200, f"{per:.1f} µs per update"))

for name, ok, info in res:
    print(("PASS " if ok else "FAIL ") + name, "|", info)
app.quit()
