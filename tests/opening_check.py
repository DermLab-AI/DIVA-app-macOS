"""The window keeps answering while something slow happens: a slide's file read (slides open in the order asked, a
trashed one not at all), the saved embeddings listed, a run recorded; what exists once DIVA is up is left out of memory
clean-ups; the graphics card is started; the cells' zoomed-out picture adds up; the Live Preview's line on quitting.
argv: project root."""
import gc
import os
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, sys.argv[1])
if not os.environ.get("DIVA_DATA"):
    os.environ["DIVA_DATA"] = tempfile.mkdtemp(prefix="diva_opening_")
import numpy as np  # noqa: E402
from PySide6.QtCore import QEventLoop, QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from workbench import cells, features, resources, runs, sessionlog, slides, theme  # noqa: E402
from workbench.app import MainWindow  # noqa: E402
from workbench.viewer import DATABASE, folder_slides  # noqa: E402

app = QApplication([])
theme.apply(app)
win = MainWindow()
win.resize(1400, 900)
win.show()
res = []


def check(name, ok, info=""):
    res.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + name + (f"  [{info}]" if not ok else ""), flush=True)


gap, last = [0.0], [time.perf_counter()]


def tick():
    now = time.perf_counter()
    gap[0], last[0] = max(gap[0], now - last[0]), now


beat = QTimer(interval=10, timeout=tick)
beat.start()


def wait(ms, until=lambda: False):
    loop, t0 = QEventLoop(), time.perf_counter()
    t = QTimer(interval=10, timeout=lambda: loop.quit() if until() or time.perf_counter() - t0 > ms / 1000 else None)
    t.start()
    loop.exec()
    t.stop()


wait(500)
by = {s.name: s for n in DATABASE for s in folder_slides(n)}
a, b = by["CMU-1-Small-Region.svs"], by["JP2K-33003-1.svs"]
real = slides.RealSlide.load_previews
slides.THUMBS.wait()
for s in by.values():
    s._previews_full = False                               # (with no thumbnail cache yet, the list read them in full)


def slow(secs):
    def load(self, full=True):
        if full and self in secs and not self._previews_full:
            time.sleep(secs[self])
        return real(self, full)
    return load


with patch.object(slides.RealSlide, "load_previews", slow({a: 1.5})):
    tick()
    gap[0] = 0.0
    win.slides.slideActivated.emit(a)
    win.slides.slideActivated.emit(b)
    win.slides.slideActivated.emit(a)                       # (asked again: once is enough)
    wait(900)
    during = gap[0]
    check("a slow file: the window answers meanwhile and says what it is doing", during < 0.3 and win.active is None
          and win.st_msg.text() == f"Opening {a.name}…", (during, win.st_msg.text()))
    wait(15000, lambda: win.active is b)
    check("the slides open in the order asked", win.open_slides == [a, b] and win.active is b, win.open_slides)
    check("... and the message goes", not win.st_msg.text().startswith("Opening"), win.st_msg.text())
win.slides.slideActivated.emit(a)
check("an open slide: at once", win.active is a)

c = by["CMU-1.svs"]
with patch.object(slides.RealSlide, "load_previews", slow({c: 0.6})):
    win.slides.slideActivated.emit(c)
    win.opener.forget([c])
    wait(1000)
check("a slide trashed meanwhile isn't opened", c not in win.open_slides)

gone = slides.RealSlide(Path(tempfile.gettempdir()) / "not there.svs")
with patch.object(MainWindow, "notify") as said:
    win.opener.open(gone)
    wait(3000, lambda: said.called)
check("a missing file: said, no tab left", said.called and gone not in win.open_slides, said.call_args)

with patch.object(Path, "stat", side_effect=AssertionError("the drive was asked")):
    rec = runs.slide_record(a)
check("a run's record: the file's size and date as read on opening", rec["file_size"] == a.path.stat().st_size
      and rec["file_modified"] == a.path.stat().st_mtime, rec)

win._emb_index = None
with patch.object(features, "embedded_index", lambda: time.sleep(0.8) or {}):
    t0 = time.perf_counter()
    first = win.embedding_scales(a)
    took = time.perf_counter() - t0
    wait(3000, lambda: win.embedding_scales(a) is not None)
check("the embeddings are looked up in the background", first is None and took < 0.1 and win.embedding_scales(a) == [],
      (first, took))

rng = np.random.default_rng(1)
n = 5000
d = np.zeros(n, cells.DTYPE)
W, H = 30011, 20077
d["x"], d["y"], d["cls"] = rng.uniform(0, W, n), rng.uniform(0, H, n), rng.integers(0, 2, n)
if "score" in d.dtype.names:
    d["score"] = 1
area = (d["y"] // cells.AREA).astype(int) * -(-W // cells.AREA) + (d["x"] // cells.AREA).astype(int)
order = np.argsort(area, kind="stable")
counts = np.bincount(area, minlength=-(-W // cells.AREA) * -(-H // cells.AREA))
cs = cells.CellSet("k", W, H, d[order], counts, name="t", classes=[["A", "#ff0000", True, False], ["B", "#00ff00", True, False]],
                   mpp=0.25)
cs.count_levels()
ok = True
for L0, L1 in zip(cs._pic["levels"], cs._pic["levels"][1:]):
    k = L0["k"].reshape(L0["gh"], L0["gw"], -1)
    k = np.pad(k, ((0, k.shape[0] % 2), (0, k.shape[1] % 2), (0, 0)))
    want = k.reshape(k.shape[0] // 2, 2, k.shape[1] // 2, 2, -1).sum((1, 3))
    ok &= np.array_equal(want, L1["k"].reshape(L1["gh"], L1["gw"], -1)) and L1["k"].dtype == np.int32
check("the cells' zoomed-out picture: every level adds up", ok and len(cs._pic["levels"]) > 3)

if sys.platform == "win32" and resources.ai_gpu():
    i = resources.dml_options()["device_id"]
    check("the graphics card is started before a model", resources._awake.get(i), resources._awake)

win.gc_guard.settle()
frozen = gc.get_freeze_count()
loop = []
loop.append(loop)
del loop
check("clean-ups skip what stays, and still collect the rest", frozen > 100000 and gc.collect() >= 1, frozen)
gc.unfreeze()


class Engine:
    cleared = 0

    def clear(self):
        self.cleared += 1


win.tools.ai.host.engine = e = Engine()
win.close()
check("quitting with the Live Preview open: its line is written", e.cleared == 1, e.cleared)
sessionlog.flush()
print(f"{sum(res)}/{len(res)} passed", flush=True)
from leave import leave  # noqa: E402
leave(0 if all(res) else 1)
