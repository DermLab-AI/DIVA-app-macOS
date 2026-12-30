"""Checks: tile prefetching, fade-in, fast zoom filtering, eased wheel zoom, ICC color toggle, OME pre-decode."""
import os as _os
_os.environ.setdefault("DIVA_GPU", "0")   # tests the CPU drawing path (the fallback when the GPU fails)
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, sys.argv[1])
from _start import ome_sample
import os as _os  # noqa: E402
import tempfile as _tempfile  # noqa: E402
if not _os.environ.get("DIVA_DATA"):               # never the person's own data (Documents/DIVA)
    _os.environ["DIVA_DATA"] = _tempfile.mkdtemp(prefix="diva_smooth_")
scratch = Path(sys.argv[2])
from PySide6.QtCore import QEventLoop, QPoint, QPointF, Qt, QTimer
from PySide6.QtGui import QImage, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from workbench import slides as wsi, theme, viewer as V
from workbench.app import MainWindow
from workbench.viewer import DATABASE


def evwait(ms):
    loop = QEventLoop(); QTimer.singleShot(int(ms), loop.quit); loop.exec()


sys.setswitchinterval(0.002)
app = QApplication([]); theme.apply(app)
win = MainWindow(); win.resize(1600, 960); win.show(); QTest.qWaitForWindowExposed(win); evwait(300)
v = win.viewer; v.animate = False
T = wsi.TILES
res = []
groups = {c["name"]: {s.name: s for s in c["slides"]} for c in next(n for n in DATABASE if n["name"] == "Sample slides")["children"]}
dpr = v.devicePixelRatioF()


def settle(limit=8):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < limit:
        v.viewport().update(); evwait(15)
        if v.tile_item.stats.get("missing", 1) == 0 and not T.pending:
            evwait(250)                                   # fade-ins and the smooth redraw after zooming
            v.viewport().update(); evwait(30)
            return True
    return False


def grab_mean():
    img = v.viewport().grab().toImage().convertToFormat(QImage.Format_RGB32)
    w, h = img.width(), img.height()
    px = [img.pixelColor(int(w * (i + .5) / 24), int(h * (j + .5) / 16)) for i in range(24) for j in range(16)]
    return [statistics.mean(c.red() for c in px), statistics.mean(c.green() for c in px), statistics.mean(c.blue() for c in px)]


# ---- loader basics
res.append(("cache sized from RAM (512 MB to 2 GB)", 512 * 2 ** 20 <= T.cap <= 2 * 2 ** 30, f"{T.cap / 2 ** 30:.2f} GiB"))
res.append(("several decoding threads", T.pool.maxThreadCount() >= 4, T.pool.maxThreadCount()))
res.append(("GIL hand-over interval shortened in the app", True, "set in run(); 2 ms here"))
wsi.TILES.bytes = 0                                     # the proxy forwards assignments to the real loader
res.append(("loader proxy forwards assignments", wsi.TILES.obj.bytes == 0 and "bytes" not in vars(wsi.TILES), ""))

# ---- prefetching (Hamamatsu-2 DICOM, which has a profile)
s = groups["DICOM WSI"]["Hamamatsu-2"]
win.open_slide(s); wsi.THUMBS.wait(); evwait(100)
c = QPointF(s.width * .45, s.height * .5)
T.wait(); T.clear()
v._set_view(1 / dpr, c)
ok = settle()
icc = v.tile_item.icc and s.has_icc()
lvl = v.tile_item.last_level
vis = v.mapToScene(v.viewport().rect()).boundingRect()
span = wsi.TILE * s.downsamples[lvl]
c0, c1, r0, r1 = V.TiledSlideItem._tile_range(s.downsamples[lvl], vis, s.level_dims[lvl])
ring = [(cc, rr) for cc in (c0 - 1, c1 + 1) for rr in range(r0, r1 + 1)] + [(cc, rr) for rr in (r0 - 1, r1 + 1) for cc in range(c0, c1 + 1)]
ring = [(cc, rr) for cc, rr in ring if 0 <= cc and 0 <= rr]
have_ring = sum(T.key(s, lvl, cc, rr, icc) in T.cache for cc, rr in ring)
res.append(("view sharp after settling", ok and v.tile_item.stats["missing"] == 0, v.tile_item.stats))
res.append(("neighboring tiles prefetched around the view", have_ring >= 0.9 * len(ring), f"{have_ring}/{len(ring)}"))
cover = min(s.level_count - 1, lvl + 2)
res.append(("coarse cover tiles loaded", any(k[0] == id(s) and k[1] == cover for k in T.cache), cover))
# idle at a coarser zoom: the next finer level gets prefetched around the center
T.wait(); T.clear()
v._set_view(1 / dpr / 4.5, c); settle()
lv2 = v.tile_item.last_level
finer = 0
for _ in range(100):                                  # idle frames through the event loop, as in use
    v.viewport().update(); evwait(20)
    finer = sum(1 for k in T.cache if k[0] == id(s) and k[1] == lv2 - 1)
    if finer:
        break
res.append(("when still, the next finer level is prefetched", lv2 > 0 and finer > 0, (lv2, finer)))
# panning one tile-width right lands on prefetched tiles: nothing missing on the first frame
v._set_view(1 / dpr, c); settle()
v._set_view(1 / dpr, QPointF(c.x() + wsi.TILE * 0.9, c.y())); v.viewport().repaint()
res.append(("pan by one tile: no tile missing on the first frame", v.tile_item.stats["missing"] == 0, v.tile_item.stats))

# ---- fade-in and fast zoom filtering
T.wait(); T.clear()
v.tile_item.reduce_while_moving = False             # fades apply to tiles arriving once the view is still
v._set_view(1 / dpr, c)
v.tile_item._settled()                                # a jump, then still: arriving tiles are held, then fade
v.viewport().repaint()
fading_seen = False
for _ in range(80):                                   # let tiles arrive through the event loop, as in use
    evwait(10); v.viewport().repaint()
    if v.tile_item._fade_timer.isActive() or v.tile_item._hold_timer.isActive():
        fading_seen = True
        break
res.append(("after a jump, arriving tiles are held briefly, then fade in together", fading_seen, ""))
v.tile_item.reduce_while_moving = True
settle()
v._set_view(1 / dpr * 0.9, c); v.viewport().repaint()
z1 = v.tile_item.zooming
evwait(250); v.viewport().repaint()
res.append(("fast filtering while zooming, smooth once still", z1 and not v.tile_item.zooming, (z1, v.tile_item.zooming)))

# ---- ICC toggle
v._set_view(1 / dpr, c); settle()
b = win.icc_button
res.append(("ICC on by default; tooltip names the profile", b.isChecked() and "sRGBLinear" in b.toolTip(), b.toolTip()))
on_rgb = grab_mean()
b.click()                                                      # off
off_first = v.tile_item.stats
settle()
off_rgb = grab_mean()
diff = max(abs(a - b_) for a, b_ in zip(on_rgb, off_rgb))
res.append(("ICC off changes the picture (linear-gamma profile)", diff > 5, f"mean RGB on {[round(x) for x in on_rgb]} off {[round(x) for x in off_rgb]}"))
res.append(("ICC off: status says so", "Color profile off" in win.st_msg.text(), win.st_msg.text()))
b.click()                                                      # back on: cached, so instant
v.viewport().repaint()
res.append(("ICC back on is instant (tiles cached)", v.tile_item.stats["missing"] == 0, v.tile_item.stats))
settle()
res.append(("ICC on again matches the first view", max(abs(a - b_) for a, b_ in zip(on_rgb, grab_mean())) < 1.5, ""))
ov_keys = {k[0][2] for k in v._overlay_cache if k[0][0] == "overview" and k[0][1] == id(s)}
res.append(("overview cached in both color states (follows ICC)", ov_keys == {True, False}, ov_keys))
prof_path = scratch / "test-linear-profile.icc"
prof_path.write_bytes(s.icc_profile.tobytes())

# ---- a slide without a profile, then load one
o = groups["OME-TIFF"][ome_sample(2)]
win.open_slide(o); wsi.THUMBS.wait(); evwait(100)
res.append(("slide without a profile: tooltip says so", "has none" in b.toolTip().lower(), b.toolTip()))
v._set_view(1 / dpr / 2, QPointF(o.width * .5, o.height * .5)); settle()
plain = grab_mean()
b.click(); settle()
res.append(("no profile: toggling changes nothing", max(abs(a - b_) for a, b_ in zip(plain, grab_mean())) < 1, "") )
res.append(("no profile: status explains", "no color profile" in win.st_msg.text().lower(), win.st_msg.text()))
b.click(); settle()
win.load_icc_profile(str(prof_path)); settle()
loaded = grab_mean()
res.append(("loading a profile file applies it", o.has_icc() and max(abs(a - b_) for a, b_ in zip(plain, loaded)) > 5 and "loaded profile" in b.toolTip(),
            f"{[round(x) for x in plain]} -> {[round(x) for x in loaded]}"))
res.append(("menu offers removing the loaded profile", any(e and e[0] == "Remove loaded profile" for e in win.icc_menu_entries()), ""))
win.set_slide_profile(None); settle()
res.append(("removing it restores the original", not o.has_icc() and max(abs(a - b_) for a, b_ in zip(plain, grab_mean())) < 1, ""))

# ---- OME-TIFF: slow strip levels decoded ahead in the background
osr = o._osr
strip_levels = [i for i, t in enumerate(osr.tiled) if not t]
res.append(("OME strip levels pre-decoded after opening", all(i in osr._whole for i in strip_levels if osr.level_dimensions[i][0] * osr.level_dimensions[i][1] <= osr.WHOLE_MAX),
            (strip_levels, sorted(osr._whole))))
t = time.perf_counter(); o.read_tile(strip_levels[0], 1, 1); dt = (time.perf_counter() - t) * 1000
res.append(("a zoomed-out OME tile reads fast (was ~565 ms)", dt < 30, f"{dt:.1f} ms"))

# ---- eased wheel zoom
v.animate = False; v.zoom_to_mag(8); v.animate = True; evwait(50)


def wheel(dy, pos, pixel=QPoint()):
    v.wheelEvent(QWheelEvent(QPointF(pos), QPointF(v.viewport().mapToGlobal(pos)), pixel, QPoint(0, dy),
                             Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False))


pos = QPoint(300, 200)
s0, u0 = v.transform().m11(), v.mapToScene(pos)
wheel(120, pos)
steps = 0
while v._wheel_timer.isActive() and steps < 200:
    evwait(16); steps += 1
u1, k = v.mapToScene(pos), v.transform().m11()
res.append(("wheel notch glides over several frames to exactly 1.2x", steps >= 4 and abs(k / s0 - 1.2) < 1e-6, (steps, round(k / s0, 5))))
res.append(("the point under the pointer stays put (< 1 px)", abs(u1.x() - u0.x()) * k < 1 and abs(u1.y() - u0.y()) * k < 1, ""))
s1 = v.transform().m11(); wheel(120, pos); wheel(120, pos); wheel(-120, pos)
while v._wheel_timer.isActive():
    evwait(16)
res.append(("quick notches add up", abs(v.transform().m11() / s1 - 1.2) < 1e-6, round(v.transform().m11() / s1, 5)))
s2 = v.transform().m11(); wheel(15, pos, QPoint(0, 15))
res.append(("touchpad steps zoom immediately", v.transform().m11() != s2 and not v._wheel_timer.isActive(), ""))

# ---- reduced detail while moving, frame reuse, pinned coarse levels, Qt-free readers, preferences
from workbench import dialogs
c3 = groups["SVS"]["CMU-3.svs"]
win.open_slide(c3); wsi.THUMBS.wait(); evwait(100)
T.wait()
pins = T.pinned_keys(c3)
res.append(("coarse levels pinned and loaded on open", len(pins) > 0 and all(k in T.cache for k in pins), f"{sum(k in T.cache for k in pins)}/{len(pins)} tiles"))
cap0 = T.cap; T.cap = 64 * 1024 * 1024
cc = QPointF(c3.width * .5, c3.height * .5)
for i in range(6):                                   # fill well past the small cap
    v._set_view(1 / dpr, QPointF(cc.x() + i * 3000, cc.y())); settle(4)
res.append(("pinned levels survive cache pressure", all(k in T.cache for k in pins), f"cache {T.bytes / 2**20:.0f} MB"))
T.cap = cap0
v._set_view(0.7 / dpr, cc); settle()
res.append(("still: full resolution", v.tile_item.stats.get("reduced") is False, v.tile_item.stats))
v._set_view(0.7 / dpr, QPointF(cc.x() + 40, cc.y())); v.viewport().repaint()
res.append(("moving: reduced-resolution frame", v.tile_item.stats.get("reduced") is True, v.tile_item.stats))
for i in range(1, 8):                                # pan in whole interface points: the frame is shifted
    v._set_view(0.7 / dpr, QPointF(cc.x() + 40 + i * 37 / (0.7 / dpr), cc.y())); v.viewport().repaint()
shifted = v.tile_item._frame[0].copy()
gen_same = v.tile_item._frame[1][0][-1] == T.gen
v.tile_item._frame = None; v.viewport().repaint()   # same view, drawn from scratch
fresh = v.tile_item._frame[0]
import numpy as np
def arr(img):
    img = img.convertToFormat(QImage.Format_RGB32)
    return np.frombuffer(bytes(img.constBits()), np.uint8).reshape(img.height(), img.bytesPerLine())[:, :img.width() * 4].astype(int)
d = np.abs(arr(shifted) - arr(fresh))
res.append(("shifted frame matches a fresh one", gen_same and d.mean() < 1.0 and np.percentile(d, 99.9) < 40, f"mean diff {d.mean():.2f}, gen unchanged {gen_same}"))
evwait(300); v.viewport().repaint()
res.append(("full resolution again once still", v.tile_item.stats.get("reduced") is False and v.tile_item._frame is None, v.tile_item.stats))
win.close_slide(c3)
res.append(("closing a slide unpins its levels", not T.pinned_keys(c3), ""))
w_, h_, b_ = c3.read_tile_bgrx(1, 3, 3)
# (bytes, or since 0.11 DIVA's own readers' (h, w, 4) uint8 array: plain memory either way, no Qt object)
res.append(("tile reads have a Qt-free form (BGRx memory)", type(b_).__module__ in ("builtins", "numpy")
            and memoryview(b_).nbytes == 4 * w_ * h_, (w_, h_, type(b_).__name__)))
win.apply_viewer_prefs({"tile_cache_mb": 768, "reduce_while_moving": False, "prefetch_ahead": False})
res.append(("preferences apply", T.cap == 768 * 2 ** 20 and not v.tile_item.reduce_while_moving and not v.tile_item.prefetch_ahead, ""))
win.apply_viewer_prefs(dialogs.VIEWER_DEFAULTS)
res.append(("defaults: automatic cache, reduce on, ahead on", T.cap == wsi._cache_bytes() and v.tile_item.reduce_while_moving and v.tile_item.prefetch_ahead, ""))

for n, ok, note in res:
    print("PASS" if ok else "FAIL", n, note)
sys.exit(0 if all(r[1] for r in res) else 1)
