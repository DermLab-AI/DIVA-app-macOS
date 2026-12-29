"""The wand: the engine on made-up pictures (a donut: the ring alone, then ring + hole but never the
outside; an edge stops it even with the same color beyond; dragging across the edge takes both sides;
gray then blue = both; "not this"; outlines on the real edges; speed), then in the running app over a
real slide (the view as shown, a stroke's preview, the shape in the active layer at the right place,
undo, Esc, the wheel mid-stroke setting how choosy it is, zoomed in and out cost the same).
argv: project root, output folder."""
import math
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, sys.argv[1])
out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(tempfile.mkdtemp())
out.mkdir(parents=True, exist_ok=True)
os.environ["DIVA_DATA"] = tempfile.mkdtemp(prefix="diva_wand_")
import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PySide6.QtCore import QEvent, QEventLoop, QPoint, QPointF, Qt, QTimer  # noqa: E402
from PySide6.QtGui import QMouseEvent, QWheelEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from workbench import annotations as A, theme, wand as Wd  # noqa: E402
A.START_LAYERS = (("Tumor", "#e0524f"), ("Stroma", "#66bb6a"), ("Necrosis", "#f0a030"))   # written for slides that started with these
from workbench.app import MainWindow  # noqa: E402
from workbench.viewer import DATABASE, folder_slides  # noqa: E402

res = []


def check(name, ok, info=""):
    res.append((name, bool(ok), info))


def wait(ms):
    loop = QEventLoop(); QTimer.singleShot(max(0, int(ms)), loop.quit); loop.exec()


# ---------------------------------------------------------------- the engine, made-up pictures
rng = np.random.default_rng(1)
PURPLE, PINK, WHITE = (150, 90, 160), (225, 140, 170), (240, 240, 240)


def noisy(img):
    return np.clip(img + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)


img = np.full((400, 600, 3), WHITE, np.uint8)
cv2.circle(img, (200, 200), 120, PURPLE, -1)                 # a purple donut ...
cv2.circle(img, (200, 200), 50, WHITE, -1)                    # ... its hole the same white as outside
cv2.rectangle(img, (420, 60), (560, 340), PURPLE, -1)         # and a separate purple block
img = noisy(img)
s = Wd.WandStroke(img, 13)
m = s.add(200, 110, 13)
check("donut: brushing the ring selects the ring", m[110, 200] and m[200, 110] and m[290, 200])
check("... not its hole", not m[200, 200])
check("... not the outside, nor the separate block of the same color", not m[10, 10] and not m[200, 480])
g = s.polygon()
ring = math.pi * (120 ** 2 - 50 ** 2)
check("... as one polygon with a hole, its area within 3 % of the ring's",
      g.geom_type == "Polygon" and len(g.interiors) == 1 and abs(g.area - ring) / ring < 0.03, (g.geom_type, round(g.area), round(ring)))
s.add(200, 150, 13)
m = s.add(200, 200, 13)
check("dragging into the hole takes the hole too", m[200, 200] and m[200, 230] and m[110, 200])
check("... but not the outside (same white as the hole)", not m[10, 10] and not m[380, 590])
g = s.polygon()
disc = math.pi * 120 ** 2
check("... one polygon without a hole, the whole disc within 3 %",
      g.geom_type == "Polygon" and not g.interiors and abs(g.area - disc) / disc < 0.03, (round(g.area), round(disc)))

# two blocks of the same gray, touching, with a dark line between: an edge, not a color change
img = np.full((300, 600, 3), WHITE, np.uint8)
cv2.rectangle(img, (40, 40), (560, 260), (160, 160, 170), -1)
cv2.line(img, (300, 40), (300, 260), (70, 50, 90), 3)
img = noisy(img)
s = Wd.WandStroke(img, 13)
m = s.add(150, 150, 13)
check("an edge stops the selection even with the same gray beyond it", m[150, 150] and m[60, 280] and not m[150, 450])
s.add(250, 150, 13); s.add(320, 150, 13)
m = s.add(360, 150, 13)
check("brushing across the edge takes both sides", m[150, 150] and m[150, 450])

# gray then blue = both, never the pink between them; then "not this"
img = np.full((300, 600, 3), WHITE, np.uint8)
cv2.rectangle(img, (40, 40), (300, 260), (160, 160, 170), -1)    # gray
cv2.rectangle(img, (300, 40), (560, 260), (90, 110, 200), -1)    # blue, touching the gray
cv2.rectangle(img, (40, 260), (560, 290), PINK, -1)              # pink along the bottom of both
img = noisy(img)
s = Wd.WandStroke(img, 13)
m = s.add(150, 150, 13)
check("gray: the gray block", m[150, 150] and not m[150, 450] and not m[275, 150])
for x in range(160, 460, 10):
    m = s.add(x, 150, 13)
check("gray then blue: both blocks", m[150, 150] and m[150, 450])
check("... never the pink neither was brushed", not m[275, 150] and not m[275, 450])
s2 = Wd.WandStroke(img, 13)
for x in range(150, 460, 10):
    s2.add(x, 150, 13)
s2.end_segment()
for x in range(400, 500, 10):
    m = s2.add(x, 150, 13, negative=True)
check("\"not this\" over the blue takes it back out, the gray stays", m[150, 150] and not m[150, 470])

# a thin band at an object's edge (an epithelium): starting inside and dragging onto it takes it too
img = np.full((400, 600, 3), WHITE, np.uint8)
cv2.ellipse(img, (300, 200), (230, 150), 0, 0, 360, (120, 80, 160), -1)    # purple band ...
cv2.ellipse(img, (300, 200), (216, 136), 0, 0, 360, PINK, -1)              # ... 14 px wide around pink
img = noisy(img)
s = Wd.WandStroke(img, 13)
m = s.add(300, 200, 13)
check("thin band: starting inside selects the inside, not the band yet", m[200, 300] and not m[200, 524])
for x in range(310, 530, 8):
    m = s.add(x, 200, 13)
check("... dragging onto the band takes the band too, all the way round", m[200, 524] and m[200, 77] and m[57, 300])
check("... but not the white outside", not m[200, 540] and not m[10, 10] and not m[200, 60])

# the view's edge: tissue running off the top of the view; the selection meets the edge straight
img = np.full((300, 500, 3), WHITE, np.uint8)
cv2.rectangle(img, (200, 0), (300, 220), (120, 80, 160), -1)
img = noisy(img)
s = Wd.WandStroke(img, 13)
s.add(250, 20, 13)
fm = s.final_mask()
cols = np.nonzero(fm[0])[0]
check("at the view's edge the selection stops at the tissue's sides (no ledge along the edge)",
      len(cols) and cols.min() >= 197 and cols.max() <= 303, (cols.min(), cols.max()) if len(cols) else None)
x0, y0, x1, y1 = s.polygon().bounds
check("... and its shape too", x0 >= 197 and x1 <= 304 and y0 <= 0.5, (x0, y0, x1, y1))

# gaps: a small gap inside the selection is filled (a gap in tissue), unless you said "not this" to it
img = np.full((300, 300, 3), WHITE, np.uint8)
cv2.circle(img, (150, 150), 90, (120, 80, 160), -1)
cv2.circle(img, (150, 150), 18, WHITE, -1)
img = noisy(img)
s = Wd.WandStroke(img, 13)
s.add(150, 95, 13)
g = s.polygon()
check("a small gap inside the selection is filled (a gap in tissue, not a hole)",
      s.final_mask()[150, 150] and g.geom_type == "Polygon" and not g.interiors, (g.geom_type, len(getattr(g, "interiors", []))))
s.end_segment()
s.add(150, 150, 8, negative=True)
g = s.polygon()
check("... unless you brushed it with \"not this\": then it stays a hole",
      not s.final_mask()[150, 150] and g.geom_type == "Polygon" and len(g.interiors) == 1, (g.geom_type, len(getattr(g, "interiors", []))))

# the outline sits on the real edge: pale tissue (a pale outer layer) against white glass
img = np.full((300, 400, 3), WHITE, np.uint8)
cv2.rectangle(img, (0, 0), (250, 300), (130, 80, 160), -1)        # purple tissue ...
cv2.rectangle(img, (250, 0), (262, 300), (228, 190, 205), -1)     # ... with a pale pink outer layer, 12 px
img = noisy(img)
s = Wd.WandStroke(img, 13)
for y in range(60, 240, 10):
    s.add(240, y, 13)
for y in range(60, 240, 10):
    s.add(256, y, 13)
cols = np.nonzero(s.final_mask()[150])[0]
x1 = s.polygon().bounds[2]
check("the outline sits on the tissue's real edge, not in the glass beyond (pale layer against white)",
      abs(cols.max() - 262) <= 1 and abs(x1 - 263) <= 1.5, (cols.max(), round(x1, 1)))

# a wavy tissue edge with a thin dark rim, a faint halo outside it and narrow clefts at the folds (as on a
# real slide): brushing along it, the outline follows the rim's outer edge and goes into the clefts
H_, W_ = 420, 640
yy_, xx_ = np.mgrid[0:H_, 0:W_].astype(np.float32)
d_ = yy_ - (150 + 45 * np.sin(xx_ / 45.0))
img = np.zeros((H_, W_, 3), np.float32); img[:] = (246, 245, 248)
img[(d_ > -4) & (d_ <= 0)] = (226, 216, 232)            # halo
img[d_ > 0] = (110, 60, 150)                            # dark rim, 3 px
img[d_ > 3] = (236, 160, 186)                           # pink outer layer
img[d_ > 23] = (150, 95, 175)                           # purple tissue
tissue = d_ > 0
for cx in (71, 353):                                    # clefts at the folds, 7 px wide
    cv2.rectangle(img, (cx - 3, 185), (cx + 3, 235), (246, 245, 248), -1)
    tissue[185:236, cx - 3:cx + 4] = False
img = np.clip(cv2.GaussianBlur(img, (0, 0), 0.8) + rng.normal(0, 5, img.shape), 0, 255).astype(np.uint8)
s = Wd.WandStroke(img, 13)
for x in range(30, 610, 12):
    s.add(x, 150 + 45 * np.sin(x / 45.0) + 14, 13)
for x in range(600, 30, -12):
    s.add(x, 150 + 45 * np.sin(x / 45.0) + 40, 13)
fm = s.final_mask()[:330]
t_ = tissue[:330]
coast = np.zeros_like(t_); coast[:183] = True                      # the coast, apart from the clefts
beyond = cv2.distanceTransform((~t_).astype(np.uint8), cv2.DIST_L2, 3)[fm & ~t_ & coast]
check("a dark-rimmed edge with a halo: the outline stays on the rim's outer edge (never more than 1.5 px into "
      "the halo or glass)", beyond.size == 0 or beyond.max() <= 1.5, round(float(beyond.max()), 1) if beyond.size else 0)
check("... and goes into the narrow clefts instead of bridging them", not fm[200:230, 351:356].any() and
      not fm[200:230, 69:74].any())
check("... while taking the rim itself", fm[tissue[:330] & (d_[:330] > 0.5) & (d_[:330] < 2.5)].mean() > 0.95)

# speed on a view-sized picture (real H&E-like texture is slower than flat color: noise everywhere)
img = noisy(np.full((700, 1100, 3), PINK, np.uint8))
t0 = time.perf_counter(); P = Wd.Prepared(img, 13); t_prep = time.perf_counter() - t0
s = Wd.WandStroke(P)
s.brush(300, 350, 13)                                       # the first circle also sets up the edges
t0 = time.perf_counter(); s.brush(306, 352, 13); t_brush = time.perf_counter() - t0
t0 = time.perf_counter(); s.preview(); t_new = time.perf_counter() - t0
steps = []
for i in range(1, 20):
    s.brush(300 + i * 6, 350 + i * 2, 13)
    t0 = time.perf_counter(); s.preview(); steps.append(time.perf_counter() - t0)
t0 = time.perf_counter(); s.polygon(); t_poly = time.perf_counter() - t0
check("speed on a 1100 x 700 view: preparing it (done ahead, on a worker thread) under 0.5 s, recording a brush "
      "circle under 5 ms, the preview under 0.15 s, the exact shape (on a worker thread) under 1.5 s",
      t_prep < 0.5 and t_brush < 0.005 and np.median(steps) < 0.15 and t_poly < 1.5,
      (round(t_prep * 1000), round(t_brush * 1000, 1), round(t_new * 1000), round(np.median(steps) * 1000), round(t_poly * 1000)))
# the matting maths compiled (Numba) gives the NumPy version's answer
from workbench import matting as Mt  # noqa: E402
rng2 = np.random.default_rng(3)
im_ = cv2.GaussianBlur(rng2.random((90, 120, 3)).astype(np.float32), (0, 0), 1.5)
kn_ = np.ones((90, 120), bool); kn_[20:70, 30:95] = False
val_ = (np.arange(120)[None, :] < 60).astype(np.float32).repeat(90, 0)
if Mt.USE_NUMBA:
    a_nb = Mt.solve(im_, kn_, val_, ~kn_)
    Mt.USE_NUMBA = False
    a_np = Mt.solve(im_, kn_, val_, ~kn_)
    Mt.USE_NUMBA = True
    check("matting compiled with Numba: the same alpha as with NumPy (to rounding)",
          float(np.abs(a_nb - a_np).max()) < 1e-5, float(np.abs(a_nb - a_np).max()))
else:
    check("matting compiled with Numba: the same alpha as with NumPy (to rounding)", False, "Numba not installed")
check("the brush size sets the scale (a bigger brush, a coarser look)",
      Wd.WandStroke(img, 40).sigma > Wd.WandStroke(img, 10).sigma)

# a real view (CMU-1.svs, 0.5 um/px): brushing the epidermis from its middle out along it, up-right and
# down-left, takes all the connected epidermis and leaves the stroma around and inside it out (holes)
from workbench import features as F, slides as wsi  # noqa: E402
app0 = QApplication.instance() or QApplication([])
sl0 = wsi.RealSlide(wsi.SAMPLE_DIR / "svs" / "CMU-1.svs"); sl0.open()
cx_, cy_ = 42789.58, 10260.52                    # (level-0 px: where DIVA < 0.7's tissue mask put this view)
k_ = 0.5 / sl0.mpp
real = F.read_rgb(sl0, cx_ - 1155 * k_ / 2, cy_ - 800 * k_ / 2, 1155 * k_, 800 * k_, 0.5)
up = [(850 + i * 10, 430 - i * 18) for i in range(0, 11)]
down = [(850 - i * 10, 430 + i * 9) for i in range(1, 12)]
for r_ in (20, 55):
    s = Wd.WandStroke(Wd.Prepared(real, r_))
    for x, y in up + up[::-1] + down:
        s.brush(x, y, r_)
    fm = s.final_mask()
    epi = [fm[y, x] for x, y in ((850, 430), (950, 250), (760, 520), (1100, 470), (620, 620), (560, 650))]
    stroma = [fm[y, x] for x, y in ((1070, 200), (1000, 520), (820, 720), (500, 300), (200, 300))]
    check(f"a real view, brush radius {r_}: the connected epidermis is taken, the stroma around and inside it "
          "(a round papilla: a hole) is not", all(epi) and not any(stroma), (epi, stroma))

# choosiness (the wheel while brushing): the same brushing, choosier or less choosy, never just a bigger outline
s = Wd.WandStroke(Wd.Prepared(real, 20))
for x, y in up[:6]:
    s.brush(x, y, 20)
rough0, prev0 = s.rough(), s.preview()
regions, areas, t_rough = {}, {}, []
for lv in (-6, -3, 0, 3, 6):
    s.set_level(lv)
    t0 = time.perf_counter(); regions[lv] = s.rough(); t_rough.append(time.perf_counter() - t0)
    areas[lv] = int(s.preview().sum())
nested = all(not (regions[a] & ~regions[b]).any() for a, b in ((6, 3), (3, 0), (0, -3), (-3, -6)))
check("choosiness: each notch choosier selects a part of what the one before did (nested), and less choosy more",
      nested and regions[6].sum() < regions[0].sum() < regions[-6].sum(),
      (nested, [int(regions[k].sum()) for k in (-6, 0, 6)]))
check("... the edge follows: the selection shrinks as it gets choosier",
      areas[-6] >= areas[0] >= areas[6] and areas[-6] > areas[6], areas)
check("... back to normal is exactly the normal selection", np.array_equal(regions[0], rough0)
      and areas[0] == int(prev0.sum()))
s.set_level(0); s.set_level(99)
check("... it stops at LEVELS notches each way", s.level == Wd.LEVELS)
check("... the region alone (shown at once after a notch) takes tens of ms on a screen-sized view",
      max(t_rough) < 0.15, [round(t * 1000) for t in t_rough])

# ---------------------------------------------------------------- in the app, over a real slide
app = QApplication.instance() or QApplication([]); theme.apply(app)
win = MainWindow(); win.resize(1600, 960); win.show(); QTest.qWaitForWindowExposed(win); wait(300)
v = win.viewer; v.animate = False
lab = win.tools.annotate
sl = next(s for n in DATABASE for s in folder_slides(n) if s.name == "CMU-1-Small-Region.svs")
win.open_slide(sl); wait(600)
v.fit(); wait(800)
doc = lab.doc
btn = next(b for b in win.tool_buttons if b.toolTip().startswith("Wand"))
btn.click(); wait(20)
check("the Wand button picks the wand", v._tool == "wand" and btn.isChecked())
from workbench import wand_tool as WT  # noqa: E402
check("... and starts loading the compiled matting on a worker thread", bool(WT._WARMED))
v.setFocus()
vw, vh = v.viewport().width(), v.viewport().height()
rgb, valid, dpr = v.view_image()
check("the view as shown, at the screen's own resolution: an image the viewport's size in device pixels, the "
      "slide's part marked", rgb.shape == (round(vh * dpr), round(vw * dpr), 3) and valid.any() and not valid.all() and rgb[valid].mean() < 250, (rgb.shape, valid.mean()))
cv2.imwrite(str(out / "wand_view.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def press(p, mods=Qt.NoModifier):
    QTest.mousePress(v.viewport(), Qt.LeftButton, mods, p)


def move(p, mods=Qt.NoModifier):
    e = QMouseEvent(QEvent.MouseMove, QPointF(p), v.viewport().mapToGlobal(QPointF(p)), Qt.NoButton,
                    Qt.LeftButton, mods)
    QApplication.sendEvent(v.viewport(), e)


def release(p, mods=Qt.NoModifier):
    QTest.mouseRelease(v.viewport(), Qt.LeftButton, mods, p); wait(30)
    v.wand_wait()                                                 # the exact outline is worked out on a thread
    wait(10)


def tissue_point():
    """A view point on tissue: the darkest smooth spot of the slide part."""
    g = cv2.GaussianBlur(rgb.mean(-1).astype(np.float32), (0, 0), 15)
    g[~valid] = 255
    y, x = np.unravel_index(np.argmin(g), g.shape)
    return QPoint(int(x / dpr), int(y / dpr))                    # device pixels -> interface points


def at(arr, x, y):                                                # an array of the view at interface point (x, y)
    return arr[min(arr.shape[0] - 1, int(y * dpr)), min(arr.shape[1] - 1, int(x * dpr))]


c = tissue_point()
n0 = len(doc.layers[doc.active].annos) if doc.layers else 0
press(c)
for i in range(1, 8):
    move(QPoint(c.x() + 3 * i, c.y() + i))
v._wand_refresh(wait=True); wait(20)                          # (the preview is worked out on the stroke's thread)
check("brushing shows the selection as a preview", v._wand is not None and v._wand["img"] is not None)
v.viewport().grab().save(str(out / "wand_preview.png"))
release(QPoint(c.x() + 21, c.y() + 7))
layer = doc.layers[doc.active]
new = layer.annos[-1] if layer.annos else None
check("letting go adds one shape to the active layer, made by the wand",
      len(layer.annos) == n0 + 1 and new.kind == "wand", (len(layer.annos), n0))
sp = v._to_scene(QPointF(c))
import shapely  # noqa: E402
check("... at the place brushed (the shape covers the slide point under the brush)",
      new.geom.distance(shapely.Point(sp.x(), sp.y())) < 3 / v.transform().m11())
check("... no preview left", v._wand is None)
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier); wait(30)
check("Ctrl+Z takes the shape away", len(doc.layers[doc.active].annos) == n0)

press(c); move(QPoint(c.x() + 10, c.y()))
QTest.keyClick(v.viewport(), Qt.Key_Escape); wait(20)
release(QPoint(c.x() + 10, c.y()))
check("Esc drops a stroke: nothing added", v._wand is None and len(doc.layers[doc.active].annos) == n0)

def wheel(dy, p=None):
    p = p or c
    we = QWheelEvent(QPointF(p), v.viewport().mapToGlobal(QPointF(p)), QPoint(0, 0), QPoint(0, dy), Qt.LeftButton,
                     Qt.NoModifier, Qt.NoScrollPhase, False)
    QApplication.sendEvent(v.viewport(), we)


def stroke_mask():
    wd_ = v._wand
    wd_["idle"].wait(10)                          # (its thread idle: its region read from here)
    st_ = wd_["stroke"]
    return (None, None) if st_ is None else (st_.rough(), st_.level)


press(c)
for i in range(1, 6):
    move(QPoint(c.x() + 4 * i, c.y() + i))
m_norm, lv0 = stroke_mask()
s0 = v.transform().m11()
wheel(-120); wait(50)
m_up, lv1 = stroke_mask()
check("the wheel doesn't zoom in the middle of a stroke", abs(v.transform().m11() - s0) < 1e-9)
check("... wheel down makes the stroke a notch choosier: its selection a part of what it was", lv0 == 0 and lv1 == 1
      and m_up is not None and not (m_up & ~m_norm).any(), (lv0, lv1))
wheel(120); wheel(120); wait(50)
m_down, lv2 = stroke_mask()
check("... wheel up less choosy: it takes in more than at normal", lv2 == -1 and m_down is not None
      and not (m_norm & ~m_down).any() and m_down.sum() >= m_norm.sum(), lv2)
wheel(-40); wheel(-40); wait(30)
k1 = v._wand["level"]
wheel(-40); wait(50)
check("... a touchpad's small steps add up to a notch", k1 == -1 and v._wand["level"] == 0, (k1, v._wand["level"]))
wheel(-120); wait(30)
release(QPoint(c.x() + 20, c.y() + 5))
check("... the shape made is the stroke's at that choosiness, and the log says so",
      "1 notch choosier" in Path(__import__("workbench.sessionlog", fromlist=["x"]).path()).read_text(encoding="utf-8"))
press(c); move(QPoint(c.x() + 4, c.y()))
check("... the next stroke starts at normal choosiness", v._wand["level"] == 0)
release(QPoint(c.x() + 4, c.y()))
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier); wait(30)
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier); wait(30)


# the view is prepared ahead while it is still, so a press starts at once
wait(600)
check("with the wand picked and the view still, the view is prepared ahead (on a worker thread)",
      v._wand_prep is not None and v._wand_prep["key"] == v._wand_key())
v._wand_prep["thread"].join()
t0 = time.perf_counter(); press(c); t_press = time.perf_counter() - t0
release(c)
check("... and a press then starts brushing quickly (under 0.3 s at the screen's resolution)", t_press < 0.3, round(t_press * 1000))
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier); wait(30)

# a stroke begun on the last wand shape adds to it
layer = doc.layers[doc.active]
n0 = len(layer.annos)
press(c); move(QPoint(c.x() + 6, c.y())); release(QPoint(c.x() + 6, c.y()))
first = layer.annos[-1]
a0, id0 = first.geom.area, first.id
far = None
fm = v.annotations.doc.layers[doc.active].annos[-1].geom
for dx in range(20, 400, 10):                    # a point just outside the shape, on tissue
    sp = v._to_scene(QPointF(c.x() + dx, c.y()))
    if not fm.contains(shapely.Point(sp.x(), sp.y())) and at(valid, min(vw - 1, c.x() + dx), c.y()):
        far = QPoint(c.x() + dx, c.y()); break
press(c)
for x in range(c.x(), far.x() + 1, 6):
    move(QPoint(x, c.y()))
release(far)
layer = doc.layers[doc.active]
grown = layer.annos[-1]
check("a stroke begun inside the last wand shape grows that shape: no new shape, bigger, the same row",
      len(layer.annos) == n0 + 1 and grown.geom.area > a0 * 1.02 and grown.id == id0 and grown.kind == "wand",
      (len(layer.annos) - n0, round(grown.geom.area / max(a0, 1), 2)))
check("... it still holds the whole first shape", grown.geom.buffer(1e-6).covers(first.geom.buffer(-2 / v.transform().m11())))
check("... and stays selected: the wand's active shape", v.active_wand() is not None and v.active_wand()[1] is grown
      and win.tools.annotate.selected_annotations() == [grown])
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier); wait(30)
check("... Ctrl+Z takes the growth back, leaving the first shape", len(layer.annos) == n0 + 1 and
      abs(doc.layers[doc.active].annos[-1].geom.area - a0) < 1e-6 * max(a0, 1))
gm = doc.layers[doc.active].annos[-1].geom
q = None
for yy in range(40, vh - 40, 25):                # a tissue point well away from the shape
    for xx in range(40, vw - 40, 25):
        sp = v._to_scene(QPointF(xx, yy))
        if at(valid, xx, yy) and at(rgb, xx, yy).mean() < 200 and gm.distance(shapely.Point(sp.x(), sp.y())) * v.transform().m11() > 40:
            q = QPoint(xx, yy); break
    if q is not None:
        break
before = len(doc.layers[doc.active].annos)
press(q); move(QPoint(q.x() + 4, q.y())); release(QPoint(q.x() + 4, q.y()))
check("a stroke begun outside it makes a new shape", len(doc.layers[doc.active].annos) == before + 1,
      (len(doc.layers[doc.active].annos) - before, q))
newest = doc.layers[doc.active].annos[-1]
check("... selected: the new shape is the wand's active one", v.active_wand() is not None
      and v.active_wand()[1] is newest and win.tools.annotate.selected_annotations() == [newest])
QTest.keyClick(v, Qt.Key_Escape); wait(30)
check("Esc with the wand deselects it: no active shape", v.active_wand() is None
      and not win.tools.annotate.selected_annotations())
before = len(doc.layers[doc.active].annos)
press(q); move(QPoint(q.x() + 4, q.y())); release(QPoint(q.x() + 4, q.y()))
lay = doc.layers[doc.active]
check("... then a stroke inside it makes a new shape, selected", len(lay.annos) == before + 1
      and v.active_wand() is not None and v.active_wand()[1] is lay.annos[-1], len(lay.annos) - before)
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier); wait(30)
lay = doc.layers[doc.active]
check("... Ctrl+Z takes it away and the shape before is selected and active again", len(lay.annos) == before
      and v.active_wand() is not None and v.active_wand()[1] is lay.annos[-1]
      and win.tools.annotate.selected_annotations() == [lay.annos[-1]])

# any shape selected is the wand's active one: a rectangle grows (becoming a polygon) and Ctrl+Z puts it back
sp = v._to_scene(QPointF(q))
half = 15 / v.transform().m11()
n_rect = len(doc.layers[doc.active].annos)
rect = doc.add(A.rectangle(sp.x() - half, sp.y() - half, sp.x() + half, sp.y() + half), "rectangle"); wait(20)
win.tools.annotate.select_annotations([rect], doc.active); wait(20)
check("a selected rectangle is the wand's active shape", v.active_wand() is not None and v.active_wand()[1] is rect)
r_area = rect.geom.area
press(q)
for x in range(q.x(), q.x() + 61, 6):
    move(QPoint(x, q.y()))
release(QPoint(q.x() + 60, q.y()))
lay = doc.layers[doc.active]
grown_r = lay.annos[-1]
check("... a stroke begun on it grows it: no new shape, bigger, still holding the rectangle, now a polygon",
      len(lay.annos) == n_rect + 1 and grown_r.geom.area > r_area * 1.05 and grown_r.kind == "polygon"
      and grown_r.geom.buffer(1e-6).covers(rect.geom), (len(lay.annos) - n_rect, round(grown_r.geom.area / r_area, 2),
                                                         grown_r.kind))
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier); wait(30)
lay = doc.layers[doc.active]
check("... Ctrl+Z puts the rectangle back as it was", lay.annos[-1].kind == "rectangle"
      and abs(lay.annos[-1].geom.area - r_area) < 1e-6 * r_area)
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier); wait(30)            # and the rectangle itself goes
lay = doc.layers[doc.active]
check("... (the test's rectangle taken away again)", len(lay.annos) == n_rect, len(lay.annos) - n_rect)

# Alt + wand: subtract from the active shape only, with a white, dashed preview; Ctrl does nothing special
lay = doc.layers[doc.active]
target = lay.annos[-1]
others = [a.geom.wkb for a in lay.annos[:-1]]
check("the shape just made is the last wand shape", v.last_wand_target() is not None and v.last_wand_target()[1] is target)
QTest.keyPress(v, Qt.Key_Alt, Qt.AltModifier); wait(30)
check("holding Alt with the wand: the pointer shows a minus and the last wand shape is outlined", v._cut_alt)
img_alt = v.viewport().grab(); img_alt.save(str(out / "wand_alt_hover.png"))
QTest.keyRelease(v, Qt.Key_Alt, Qt.NoModifier); wait(30)
check("... letting go of Alt ends that", not v._cut_alt)
QTest.keyPress(v, Qt.Key_Control, Qt.ControlModifier); wait(10)
check("... Ctrl alone doesn't (only Alt subtracts)", not v._cut_alt)
QTest.keyRelease(v, Qt.Key_Control, Qt.NoModifier); wait(10)
a_before, id_before, n_before = target.geom.area, target.id, len(lay.annos)
n_undo = len(doc._undo)
press(q, Qt.AltModifier)
move(QPoint(q.x() + 3, q.y()), Qt.AltModifier)
v._wand_refresh(wait=True); wait(20)
wd = v._wand
check("an Alt stroke previews what it takes away: white shading, dashed outline, only inside the last wand shape",
      wd is not None and wd["subtract"] and wd["path"] is not None and not wd["path"].isEmpty()
      and not (v._wand_overlay(wd["stroke"].preview()) is None))
v.viewport().grab().save(str(out / "wand_subtract_preview.png"))
lv_a = wd["stroke"].level
alt_wheel = QWheelEvent(QPointF(q), v.viewport().mapToGlobal(QPointF(q)), QPoint(0, 0), QPoint(-120, 0), Qt.LeftButton,
                        Qt.AltModifier, Qt.NoScrollPhase, False)     # (Alt + wheel down: Qt reports it sideways)
QApplication.sendEvent(v.viewport(), alt_wheel); wait(50)
wd["idle"].wait(10)
check("an Alt stroke's wheel works too (Qt reports Alt + wheel sideways): down makes it a notch choosier",
      lv_a == 0 and wd["stroke"].level == 1, (lv_a, wd["stroke"].level))
release(QPoint(q.x() + 3, q.y()), Qt.AltModifier)
lay = doc.layers[doc.active]
after = next((a for a in lay.annos if a.id == id_before or (id_before is None and a is v.last_wand)), None)
gone = len(lay.annos) == n_before - 1
check("letting go takes it out of the last wand shape (smaller, same row; or gone if nothing is left), one undo step",
      (gone or (after is not None and after.geom.area < a_before * 0.98 and len(lay.annos) == n_before))
      and len(doc._undo) == n_undo + 1 and doc.undo_label() == "cut with the wand",
      (gone, round(after.geom.area / a_before, 3) if after else None, doc.undo_label()))
check("... and leaves every other shape as it was",
      [a.geom.wkb for a in lay.annos[:len(others)]] == others)
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier); wait(30)
lay = doc.layers[doc.active]
check("... Ctrl+Z puts it back", len(lay.annos) == n_before and abs(lay.annos[-1].geom.area - a_before) < 1e-6 * a_before)
n_now = len(lay.annos)
press(q, Qt.ControlModifier); move(QPoint(q.x() + 3, q.y()), Qt.ControlModifier); release(QPoint(q.x() + 3, q.y()), Qt.ControlModifier)
lay = doc.layers[doc.active]
check("a Ctrl stroke is an ordinary stroke (it grows the shape it starts on, takes nothing away)",
      len(lay.annos) == n_now and lay.annos[-1].geom.area >= a_before * 0.999, (len(lay.annos) - n_now))
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier); wait(30)
saved, v.last_wand = v.last_wand, None
n_now = len(doc.layers[doc.active].annos)
press(q, Qt.AltModifier); release(q, Qt.AltModifier)
check("with no wand shape to take from, an Alt stroke does nothing and says so",
      v._wand is None and len(doc.layers[doc.active].annos) == n_now and "No shape selected" in win.st_msg.text(), win.st_msg.text())
v.last_wand = saved

# letting go: the shape goes in at once with the quick edge, then the exact edge replaces it in place
sent = []
v.wandShape.connect(lambda r: sent.append(r))
v.last_wand = None                                # a new shape (not growing the one already at q)
lay = doc.layers[doc.active]
n_before, n_undo = len(lay.annos), len(doc._undo)
press(q)
for i in range(1, 6):
    move(QPoint(q.x() + 4 * i, q.y() + 2 * i))
t0 = time.perf_counter()
QTest.mouseRelease(v.viewport(), Qt.LeftButton, Qt.NoModifier, QPoint(q.x() + 20, q.y() + 10))
while len(doc.layers[doc.active].annos) == n_before and time.perf_counter() - t0 < 5:
    wait(5)
t_shown = time.perf_counter() - t0
quick_anno = doc.layers[doc.active].annos[-1] if len(doc.layers[doc.active].annos) > n_before else None
quick_geom = quick_anno.geom if quick_anno is not None else None
check("letting go puts the shape in at once (the quick edge), well before its exact edge is worked out",
      quick_anno is not None and t_shown < 0.6 and len(sent) >= 1 and not sent[0]["final"], round(t_shown, 2))
v.wand_wait(); wait(20)
lay = doc.layers[doc.active]
final = [r for r in sent if r["final"]]
check("... then the exact edge replaces it: the same shape object and row, its outline the exact one",
      final and lay.annos[-1] is quick_anno and quick_anno.geom.equals(A.polygonal(final[0]["geom"]))
      and len(lay.annos) == n_before + 1, (len(final), len(lay.annos) - n_before))
check("... all one undo step", len(doc._undo) == n_undo + 1, len(doc._undo) - n_undo)
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier); wait(30)
check("... which Ctrl+Z takes away", len(doc.layers[doc.active].annos) == n_before)
v.wandShape.disconnect()
v.wandShape.connect(win._wand_shape)
while len(doc.layers[doc.active].annos) > n0:
    QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier); wait(30)

# smooth: the brush circles, previews and outlines on the stroke's own thread; the window keeps running
beats = []
hb = QTimer(); hb.setInterval(1); hb.timeout.connect(lambda: beats.append(time.perf_counter())); hb.start()
wait(600)                                          # (the view prepared ahead)
v.last_wand = None
lay = doc.layers[doc.active]
n_before, n_undo = len(lay.annos), len(doc._undo)
t0 = time.perf_counter(); press(q); t_press = time.perf_counter() - t0
td0 = time.perf_counter()
for i in range(1, 31):                             # a mouse move every 16 ms, as a real mouse sends them
    wait(16); move(QPoint(q.x() + 3 * i, q.y() + i))
td1 = time.perf_counter()
g_ = np.diff([b for b in beats if td0 <= b <= td1])
check("pressing doesn't hold up the window (under 30 ms)", t_press < 0.03, round(t_press * 1000))
check("... nor does brushing: no gap over 60 ms in the window's work while dragging",
      len(g_) > 0 and g_.max() < 0.06, round(float(g_.max()) * 1000) if len(g_) else None)
v._wand_refresh(wait=True)
wd = v._wand
m_ = wd["mask"]
rows_, cols_ = np.flatnonzero(m_.any(1)), np.flatnonzero(m_.any(0))
check("... the preview is an image of the selection's box only (plus a pixel), not of the whole view",
      wd["img"] is not None and wd["img"].width() == min(m_.shape[1], cols_[-1] + 2) - max(0, cols_[0] - 1)
      and wd["img"].height() == min(m_.shape[0], rows_[-1] + 2) - max(0, rows_[0] - 1)
      and wd["img_at"] == (max(0, int(cols_[0]) - 1), max(0, int(rows_[0]) - 1)), (wd["img"].size() if wd["img"] else None))
end_ = QPoint(q.x() + 90, q.y() + 30)
QTest.mouseRelease(v.viewport(), Qt.LeftButton, Qt.NoModifier, end_); wait(10)
t0 = time.perf_counter(); press(QPoint(end_.x() - 6, end_.y() - 2)); t_grow = time.perf_counter() - t0
via_pending = v._wand is not None and v._wand.get("pending") is not None
for i in range(1, 8):
    wait(16); move(QPoint(end_.x() + 4 * i, end_.y() + 2 * i))
release(QPoint(end_.x() + 28, end_.y() + 14))
lay = doc.layers[doc.active]
check("a stroke begun on the one just let go, before its shape is in, grows that shape without waiting at the press "
      "(under 30 ms): one shape, two undo steps",
      t_grow < 0.03 and len(lay.annos) == n_before + 1 and len(doc._undo) == n_undo + 2
      and doc.undo_label() == "grow with the wand", (round(t_grow * 1000), via_pending, len(lay.annos) - n_before,
                                                     len(doc._undo) - n_undo, doc.undo_label()))
grown_ = lay.annos[-1]
press(QPoint(end_.x(), end_.y())); move(QPoint(end_.x() + 6, end_.y()))
QTest.mouseRelease(v.viewport(), Qt.LeftButton, Qt.NoModifier, QPoint(end_.x() + 6, end_.y())); wait(10)
far_ = c if grown_.geom.distance(shapely.Point(v._to_scene(QPointF(c)).x(), v._to_scene(QPointF(c)).y())) > 0 else None
if far_ is not None:
    t0 = time.perf_counter(); press(far_); t_new = time.perf_counter() - t0
    move(QPoint(far_.x() + 4, far_.y())); release(QPoint(far_.x() + 4, far_.y()))
    check("... and one begun elsewhere meanwhile makes a new shape", len(doc.layers[doc.active].annos) == n_before + 2,
          (len(doc.layers[doc.active].annos) - n_before, round(t_new * 1000)))
hb.stop()
while len(doc.layers[doc.active].annos) > n0:
    QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier); wait(30)
from workbench import matting as Mt  # noqa: E402
check("the exact edge's maths leaves processor threads for the window (half the threads, less one)",
      Mt.THREADS == max(1, min(8, (os.cpu_count() or 2) // 2 - 1)), Mt.THREADS)

# a view slow to prepare (as when the tile readers keep every core busy on a slide just opened, 5 Dec 2026): a
# second press while the first stroke's shape can't be in yet is queued, not waited for by the window
from workbench import sessionlog as SL, wand as Wd  # noqa: E402
lowered = []
real_low, real_prep = Mt.low_priority, Wd.Prepared.__init__
Mt.low_priority = lambda: (lowered.append((threading.current_thread().name, time.perf_counter())), real_low())


def slow_prep(self, *a, **k):
    time.sleep(1.5)
    real_prep(self, *a, **k)


Wd.Prepared.__init__ = slow_prep
v._wand_prep = None                                # (nothing prepared ahead)
lay = doc.layers[doc.active]
n_before, n_undo = len(lay.annos), len(doc._undo)
beats.clear(); hb.start()
t0 = time.perf_counter(); press(q); t1 = time.perf_counter() - t0
busy1 = v.viewport().cursor().shape() == Qt.BusyCursor
for i in range(1, 6):
    wait(16); move(QPoint(q.x() + 3 * i, q.y() + i))
QTest.mouseRelease(v.viewport(), Qt.LeftButton, Qt.NoModifier, QPoint(q.x() + 15, q.y() + 5)); wait(10)
wd1 = v._wand_jobs[-1] if v._wand_jobs else None
t0 = time.perf_counter(); press(QPoint(q.x() + 6, q.y() + 2)); t2 = time.perf_counter() - t0
queued = v._wand is not None and bool(v._wand.get("deferred"))
busy2 = v.viewport().cursor().shape() == Qt.BusyCursor
td0 = time.perf_counter()
for i in range(1, 6):
    wait(16); move(QPoint(q.x() + 6 + 4 * i, q.y() + 2 + 2 * i))
QTest.mouseRelease(v.viewport(), Qt.LeftButton, Qt.NoModifier, QPoint(q.x() + 26, q.y() + 12))
wait(400)
td1 = time.perf_counter()
g_ = np.diff([b for b in beats if td0 <= b <= td1])
end_t = time.perf_counter() + 20
while (v.wand_busy() or v._wand is not None) and time.perf_counter() < end_t:
    wait(50)
hb.stop()
Wd.Prepared.__init__ = real_prep
lay = doc.layers[doc.active]
check("view slow to prepare: a press starts at once (under 30 ms) and shows the busy pointer while it waits",
      t1 < 0.03 and busy1, (round(t1 * 1000), busy1))
check("... a second press before the first shape is in is queued, not waited for (under 30 ms, busy pointer), the "
      "window working meanwhile (no gap over 100 ms)", t2 < 0.03 and queued and busy2 and len(g_) and g_.max() < 0.1,
      (round(t2 * 1000), queued, busy2, round(float(g_.max()) * 1000) if len(g_) else None))
check("... then it starts on the view as it was at its press: it grows the first shape (one shape, two undo steps)",
      len(lay.annos) == n_before + 1 and len(doc._undo) == n_undo + 2 and doc.undo_label() == "grow with the wand",
      (len(lay.annos) - n_before, len(doc._undo) - n_undo, doc.undo_label()))
check("... and the wand pointer is back", v.viewport().cursor().shape() != Qt.BusyCursor)
tq = wd1["t"].get("quick") if wd1 else None
check("the view's preparation and the stroke up to its quick edge run at normal priority; only the exact edge below",
      wd1 is not None and tq is not None and not any(n == "wand-prepare" for n, _ in lowered)
      and all(t >= tq for n, t in lowered if n == "wand-stroke") and any(n == "wand-stroke" for n, _ in lowered),
      (sorted({n for n, _ in lowered}), tq is not None))
Mt.low_priority = real_low
log_ = Path(SL.path()).read_text(encoding="utf-8")
check("the session log has each stroke's timings: queued, view ready, let go, shape in, exact edge",
      "[wand] queued behind the last stroke" in log_ and "view ready" in log_ and "shape in" in log_
      and "[wand] exact edge in" in log_)
time.sleep(0.5); wait(150)
check("... and the window not responding for half a second",
      "[stall] the window didn't respond for 0.4" in Path(SL.path()).read_text(encoding="utf-8")
      or "[stall] the window didn't respond for 0.5" in Path(SL.path()).read_text(encoding="utf-8"))

# slow work in the log: where the thread was and who used the processor; a slow stroke kept to replay
WT.SLOW_STROKE = 0.0                               # (every stroke counts as slow here)
press(q)
for i in range(1, 5):
    move(QPoint(q.x() + 4 * i, q.y()))
release(QPoint(q.x() + 16, q.y()))
WT.SLOW_STROKE = 3.0
log_ = Path(SL.path()).read_text(encoding="utf-8")
check("a slow wand stroke: the log says where its thread was and who used the processor (each thread, the "
      "computer, page faults)", "[slow] wand stroke after letting go:" in log_ and "where (" in log_
      and "this thread" in log_ and "% busy" in log_ and "page faults/s" in log_)
check("... and each stroke's line times every step after letting go, the previews while brushing and its size",
      "circles left" in log_ and "selection" in log_ and "outline" in log_ and "processor" in log_
      and "previews," in log_ and "looks," in log_ and "px selected" in log_ and "(matting" in log_)
reps = sorted((Path(SL.folder()) / "wand-replays").glob("wand *.npz"))
check("... the slow stroke kept to replay", "kept to replay" in log_ and len(reps) >= 1)
import subprocess  # noqa: E402
rp = subprocess.run([sys.executable, str(Path(sys.argv[1]) / "tools" / "replay_wand.py"), str(reps[-1])],
                    capture_output=True, text=True, timeout=180) if reps else None
check("... tools/replay_wand.py runs it again, timing each step", rp is not None and rp.returncode == 0
      and "selection" in rp.stdout and "exact edge" in rp.stdout, rp.stderr[-300:] if rp else None)
time.sleep(1.4); wait(400)                         # the window's thread stuck for over a second
log_ = Path(SL.path()).read_text(encoding="utf-8")
check("the window stuck for over a second: the log says where its thread was",
      "[stall] detail: the window's thread" in log_ and "wand_check.py" in log_.split("[stall] detail:")[-1])
while len(doc.layers[doc.active].annos) > n0:
    QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier); wait(30)

# zoomed in: the same view size, the same cost, and the shape is small in slide pixels
v.zoom_by(8.0); wait(1200)
rgb, valid, dpr = v.view_image()
c2 = tissue_point()
t0 = time.perf_counter(); press(c2); t_press = time.perf_counter() - t0
release(c2)
layer = doc.layers[doc.active]
small = layer.annos[-1] if layer.annos else None
check("zoomed in 8x: the wand works on the same screen-sized view (same cost)",
      rgb.shape == (round(vh * dpr), round(vw * dpr), 3) and t_press < 0.6, round(t_press * 1000))
check("... and its shape fits inside what's on screen", small is not None and
      small.geom.bounds[2] - small.geom.bounds[0] <= vw / v.transform().m11() + 1, small.geom.bounds if small else None)

for name, ok, info in res:
    print(("PASS " if ok else "FAIL ") + name + (f"  [{info}]" if info and not ok else ""))
print(f"{sum(o for _, o, _ in res)}/{len(res)} passed")
win.close()
sys.exit(0 if all(o for _, o, _ in res) else 1)
