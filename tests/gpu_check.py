"""GPU slide layer in the running app (opens a window: GPU drawing needs a real screen).
Checks: the layer starts and takes over from CPU drawing; the picture matches the CPU picture; no
unpainted pixels inside the slide while tiles load after jumps; frame cost; ICC switch; closing and
reopening slides; annotations still drawn on top; and the CPU fallback when the GPU path fails.
argv: project root, output folder."""
import os
import statistics
import sys
import tempfile
import time
import traceback
from pathlib import Path

sys.path.insert(0, sys.argv[1])
from _start import ome_sample
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(tempfile.mkdtemp())
OUT.mkdir(exist_ok=True)
os.environ["DIVA_DATA"] = tempfile.mkdtemp(prefix="diva_gpu_")
errors = []
sys.excepthook = lambda *a: errors.append("".join(traceback.format_exception(*a)))

from workbench import gpu as gpu_mod      # noqa: E402
gpu_mod.choose_adapter()
from PySide6.QtCore import QEventLoop, QPointF, QRectF, QTimer  # noqa: E402
from PySide6.QtGui import QColor, QImage  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

app = QApplication([])
from workbench import annotations as A, slides as wsi, theme  # noqa: E402
A.START_LAYERS = (("Tumor", "#e0524f"), ("Stroma", "#66bb6a"), ("Necrosis", "#f0a030"))   # written for slides that started with these
from workbench.app import MainWindow  # noqa: E402
from workbench.viewer import DATABASE, folder_slides  # noqa: E402

theme.apply(app)
res = []


def check(name, ok, info=""):
    res.append((name, bool(ok), info))


def wait(ms):
    loop = QEventLoop(); QTimer.singleShot(int(ms), loop.quit); loop.exec()


def slide(name):
    return next(s for n in DATABASE for s in folder_slides(n) if s.name == name)


win = MainWindow(); win.resize(1500, 900); win.move(0, 0); win.show(); win.raise_(); win.activateWindow()
wait(500)
v = win.viewer; v.animate = False
layer = v.gpu
check("GPU layer created", layer is not None, v.gpu_error)

sl = slide("CMU-1.svs")
win.open_slide(sl); wait(300)
for _ in range(40):
    if v.gpu_active():
        break
    wait(50)
check("GPU layer took over drawing", v.gpu_active(), (layer and layer.ok, v.gpu_error))
print("device:", layer.device if layer else None, flush=True)


def gpu_frame():
    layer.update(); wait(80)
    return layer.grabFramebuffer()


BG = QColor(theme.BG_DEEP).rgb() & 0xFFFFFF


def gaps(img):
    """Pixels inside the open slide showing the bare canvas color (nothing drawn there)."""
    cur = v.slide
    r = v.mapFromScene(QRectF(0, 0, cur.width, cur.height)).boundingRect().intersected(v.viewport().rect())
    k = img.width() / max(1, v.viewport().width())
    x0, y0 = int(r.left() * k) + 2, int(r.top() * k) + 2
    x1, y1 = int((r.right() + 1) * k) - 2, int((r.bottom() + 1) * k) - 2
    n = 0
    for y in range(max(0, y0), min(img.height(), y1), 3):
        for x in range(max(0, x0), min(img.width(), x1), 2):
            if img.pixel(x, y) & 0xFFFFFF == BG:
                n += 1
    return n


# ---- jumps: no gaps while loading, then complete
worst = 0
frames = 0
for fx, fy, mag in ((0.45, 0.55, 2.0), (0.62, 0.48, 10), (0.35, 0.6, 20), (0.55, 0.4, 40), (0.5, 0.5, 5)):
    s = mag / sl.base_mag
    v.resetTransform(); v.scale(s, s); v.centerOn(QPointF(sl.width * fx, sl.height * fy)); v._zoom_changed()
    for t in (1, 30, 80, 200):
        wait(t)
        img = layer.grabFramebuffer(); frames += 1
        worst = max(worst, gaps(img))
    wsi.TILES.wait(); wait(250)
check(f"no unpainted pixels inside the slide while loading ({frames} frames, 5 jumps)", worst == 0, worst)

# ---- pixel-exact: at 1:1 (one screen pixel per scanned pixel) each screen pixel is the tile's pixel
import random  # noqa: E402
img0 = layer.grabFramebuffer()
k = img0.width() / v.viewport().width()               # device px per interface point
v.resetTransform(); v.scale(1 / k, 1 / k); v.centerOn(QPointF(sl.width * 0.27, sl.height * 0.62)); v._zoom_changed()
v.tile_item._settled()
wsi.TILES.wait(); wait(400); wsi.TILES.wait(); wait(300)
img = gpu_frame()
img.save(str(OUT / "gpu_1to1.png"))
tr = v.viewportTransform()
m, dx, dy = tr.m11(), tr.dx(), tr.dy()
T = wsi.TILES
icc = v.tile_item.icc and sl.has_icc()
rng = random.Random(5)
same = tried = 0
vals = []
for _ in range(400):
    x, y = rng.randrange(40, img.width() - 40), rng.randrange(40, img.height() - 40)
    sx, sy = ((x + 0.5) / k - dx) / m, ((y + 0.5) / k - dy) / m
    if not (0 <= sx < sl.width and 0 <= sy < sl.height):
        continue
    col, row = int(sx) // wsi.TILE, int(sy) // wsi.TILE
    tile = T.cache.get(T.key(sl, 0, col, row, icc))
    if tile is None:
        continue
    tried += 1
    want = QColor(tile.pixel(int(sx) - col * wsi.TILE, int(sy) - row * wsi.TILE))
    got = QColor(img.pixel(x, y))
    vals.append(want.red())
    if max(abs(want.red() - got.red()), abs(want.green() - got.green()), abs(want.blue() - got.blue())) <= 2:
        same += 1
check(f"at 1:1 the GPU shows the slide's own pixels ({same}/{tried} sampled pixels identical)",
      tried >= 200 and same >= tried * 0.98, (same, tried))
check("those samples cover real image detail (not a blank area)", len(vals) > 50 and statistics.pstdev(vals) > 5,
      statistics.pstdev(vals) if vals else None)

# ---- frame cost while panning
times = []
t_end = time.perf_counter() + 2.5
step = 0
while time.perf_counter() < t_end:
    v.horizontalScrollBar().setValue(v.horizontalScrollBar().value() + (6 if (step // 40) % 2 == 0 else -6))
    step += 1
    wait(16)
    if layer.stats:
        times.append(layer.stats["ms"])
med = statistics.median(times) if times else 99
check("GPU frame preparation while panning under 4 ms (median)", med < 4, f"{med:.2f} ms, {len(times)} samples")
print(f"pan: GPU frame prep median {med:.2f} ms, p95 {sorted(times)[int(len(times) * 0.95)]:.2f} ms; "
      f"{layer.stats.get('textures')} textures, {layer.stats.get('mb', 0):.0f} MB", flush=True)

# ---- ICC switch, other slides, closing and reopening
win.icc_button.setChecked(not win.icc_button.isChecked()); wait(300)
win.icc_button.setChecked(not win.icc_button.isChecked()); wait(300)
for name in ("CMU-3.svs", ome_sample(1), "3DHISTECH-1"):
    try:
        win.open_slide(slide(name)); wait(500); wsi.TILES.wait(); wait(200)
        check(f"{name}: drawn on the GPU without gaps", v.gpu_active() and gaps(gpu_frame()) == 0)
    except StopIteration:
        pass
for s_ in list(win.open_slides):
    win.close_slide(s_)
wait(200)
check("all slides closed: empty view, GPU still fine", v.slide is None and v.gpu_active())
win.open_slide(sl); wait(400); wsi.TILES.wait(); wait(200)
check("reopened slide draws", v.gpu_active() and gaps(gpu_frame()) == 0)

# ---- annotations still drawn on top of the GPU slide (screen capture of DIVA's window only)
from PySide6.QtCore import QPoint  # noqa: E402
doc = win.tools.annotate.doc
import shapely  # noqa: E402
c_scene = v.mapToScene(v.viewport().rect().center())
doc.add(shapely.box(c_scene.x() - 3000, c_scene.y() - 2000, c_scene.x() + 3000, c_scene.y() + 2000))
for _ in range(60):                                  # until the GPU has drawn it (then one more frame)
    layer.update(); wait(50)
    if layer.stats.get("anno_vertices"):
        break
wait(150)
gw = v.viewport()
if sys.platform == "darwin":
    # The Metal layer is a sibling of the transparent viewport. QWidget.grab()
    # alone only captures the transparent overlay. Read back the rendered GPU image.
    shot = gpu_frame()
    ours = True
else:
    # The check reads the screen (what the GPU really put there), so DIVA's window must be the one on it. Windows
    # doesn't let a background process come to the front while someone uses another window (the foreground lock):
    # the grab caught the window in front instead (5 Dec 2026). So: always-on-top for the grab (Windows' own call:
    # Qt's flag would rebuild the window and its GPU setup), and check the window at the viewer's center is DIVA's.
    import ctypes  # noqa: E402
    from ctypes import wintypes  # noqa: E402
    u32 = ctypes.windll.user32
    u32.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                 ctypes.c_uint]
    u32.WindowFromPoint.argtypes = [wintypes.POINT]
    u32.WindowFromPoint.restype = wintypes.HWND
    u32.GetAncestor.argtypes = [wintypes.HWND, ctypes.c_uint]
    u32.GetAncestor.restype = wintypes.HWND
    hwnd = int(win.winId())
    SWP_KEEP = 0x0001 | 0x0002 | 0x0010                  # no size, no move, no activation
    u32.SetWindowPos(hwnd, wintypes.HWND(-1), 0, 0, 0, 0, SWP_KEEP)        # HWND_TOPMOST
    wait(200)
    top_left = gw.mapToGlobal(QPoint(0, 0))
    mid = gw.mapToGlobal(gw.rect().center())
    k = gw.screen().devicePixelRatio()                   # Qt's points -> the screen's pixels (WindowFromPoint's)
    sg = gw.screen().geometry()
    hit = u32.WindowFromPoint(wintypes.POINT(int(sg.x() + (mid.x() - sg.x()) * k), int(sg.y() + (mid.y() - sg.y()) * k)))
    ours = bool(hit) and (u32.GetAncestor(hit, 2) or 0) == hwnd          # GA_ROOT
    shot = app.primaryScreen().grabWindow(0, top_left.x(), top_left.y(), gw.width(), gw.height()).toImage()
    u32.SetWindowPos(hwnd, wintypes.HWND(-2), 0, 0, 0, 0, SWP_KEEP)        # HWND_NOTOPMOST again
shot.save(str(OUT / "screen_with_annotation.png"))
centre = shot.pixelColor(shot.width() // 2, shot.height() // 2)
if ours:
    check("annotation fill shows over the GPU slide (reddish center; DIVA's window on top for the screen grab)",
          centre.red() > centre.blue() + 10, centre.name())
else:
    print("SKIP annotation fill over the GPU slide: another window covers DIVA's, the screen grab can't see it",
          flush=True)
doc.undo()

# ---- uploads: a view of ~150 decoded tiles reaches the screen in a few frames (time-budgeted uploads)
dpr = v.devicePixelRatioF()
ds = sl.downsamples[1] * 0.99                         # the zoom with the most level-0 tiles in view
v.resetTransform(); v.scale(1 / (ds * dpr), 1 / (ds * dpr)); v.centerOn(QPointF(sl.width / 2, sl.height / 2))
v._zoom_changed(); v.tile_item._settled()
for _ in range(6):
    wsi.TILES.wait(); wait(300)
n_tiles = v.tile_item.stats.get("tiles", 0)
layer._drop_all()
renders = []
real_render = layer._render
layer._render = lambda cb: (real_render(cb), renders.append(dict(layer.stats)))
t0 = time.perf_counter()
layer.update()
while time.perf_counter() - t0 < 5 and not (renders and not renders[-1].get("more", True)):
    wait(5)
layer._render = real_render
frames_seen = len(renders)
ms = (time.perf_counter() - t0) * 1000
# a full view's worth: ~150 tiles at 1440p, 80 on a 1536 x 864 screen at 125 %; scaled to this screen
want_tiles = int(100 * (gw.width() * gw.height() * dpr * dpr) / (1500 * 860 * 2.25))
check(f"{n_tiles} decoded tiles on screen within 12 frames ({frames_seen} frames, {ms:.0f} ms incl. fade)",
      n_tiles >= min(100, max(40, want_tiles)) and frames_seen <= 12, (n_tiles, want_tiles, frames_seen))

# ---- CPU fallback when the GPU path fails
layer.failed.emit("simulated failure")
wait(300)
win.viewer.viewport().repaint()
check("after a GPU failure the viewer draws on the CPU", v.gpu is None and v.tile_item.gpu is None
      and v.gpu_error == "simulated failure")
wsi.TILES.wait(); wait(200); v.viewport().repaint()
check("CPU drawing complete after fallback", v.tile_item.stats.get("missing") == 0, v.tile_item.stats)

check("no errors", not errors, errors[:1])
for name, ok, info in res:
    print(("PASS " if ok else "FAIL ") + name + (f"  [{info}]" if info and not ok else ""))
print(f"{sum(o for _, o, _ in res)}/{len(res)} passed")
win.close()
