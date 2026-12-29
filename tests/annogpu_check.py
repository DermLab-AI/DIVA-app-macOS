"""Annotations drawn by the GPU slide layer (and the CPU fallback's tiles), over a real slide: the GPU draws
every shown layer as triangles and outlines in the same frame as the slide; inside a shape every pixel is
the slide tinted by the same amount at every zoom, in between zooms included (no seams, no missing
squares); holes stay clear; outlines are drawn; edits re-split only what changed; hiding layers or all
annotations; undo; switching slides; the frame cost. The CPU fallback: tiles stretched while zooming
leave no seams, and zooming past 2x never leaves a square missing. argv: project root, output folder."""
import math
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, sys.argv[1])
out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(tempfile.mkdtemp())
out.mkdir(parents=True, exist_ok=True)
os.environ["DIVA_DATA"] = tempfile.mkdtemp(prefix="diva_annogpu_")
import numpy as np  # noqa: E402

from workbench import gpu as gpu_mod  # noqa: E402

gpu_mod.choose_adapter()
from PySide6.QtCore import QEventLoop, QPointF, QRectF, Qt, QTimer  # noqa: E402
from PySide6.QtGui import QImage  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

app = QApplication([])
from workbench import annomesh, annotations as A, slides as wsi, theme  # noqa: E402
A.START_LAYERS = (("Tumor", "#e0524f"), ("Stroma", "#66bb6a"), ("Necrosis", "#f0a030"))   # written for slides that started with these
from workbench.app import MainWindow  # noqa: E402
from workbench.viewer import DATABASE, folder_slides  # noqa: E402

theme.apply(app)
res = []


def check(name, ok, info=""):
    res.append((name, bool(ok), info))
    print(("PASS " if ok else "FAIL ") + name + (f"  [{info}]" if info != "" else ""), flush=True)


def wait(ms):
    loop = QEventLoop(); QTimer.singleShot(max(0, int(ms)), loop.quit); loop.exec()


def pixels(img):
    q = img.convertToFormat(QImage.Format_RGB32)
    a = np.frombuffer(q.constBits(), np.uint8, q.sizeInBytes()).copy().reshape(q.height(), q.bytesPerLine())
    return a[:, :q.width() * 4].reshape(q.height(), q.width(), 4)[..., [2, 1, 0]].astype(np.int32)


win = MainWindow(); win.resize(1600, 960); win.show(); QTest.qWaitForWindowExposed(win); wait(500)
v = win.viewer; v.animate = False
sl = next(s for n in DATABASE for s in folder_slides(n) if s.name == "CMU-1.svs")
win.open_slide(sl); wait(400)
for _ in range(60):
    if v.gpu_active():
        break
    wait(50)
layer = v.gpu
check("the GPU layer draws the slide", v.gpu_active(), layer.device if layer else v.gpu_error)
doc = win.tools.annotate.doc
item = v.annotations


def frame():
    layer.update(); wait(60)
    return dict(layer.stats)


def settle():
    v.viewport().update()
    wsi.TILES.wait(); wait(250); wsi.TILES.wait(); wait(150)
    frame()


# a big polygon like the one in the report, with a hole cut out of it (Alt: a cut)
th = np.asarray(sl._osr.get_thumbnail((512, 512)).convert("L"), np.float32)
b = 40
best = min(((th[j:j + b, i:i + b].mean(), i, j) for j in range(0, th.shape[0] - b, 8) for i in range(0, th.shape[1] - b, 8)))
k = sl.width / th.shape[1]
cx, cy = (best[1] + b / 2) * k, (best[2] + b / 2) * k
R = 3000
poly = A.polygon([(cx - R, cy - 0.6 * R), (cx + 0.2 * R, cy - R), (cx + R, cy - 0.4 * R), (cx + 0.6 * R, cy + R),
                  (cx - R, cy + 0.6 * R)])
lay = doc.layers[doc.active]
doc.add(poly, "polygon")
doc.cut(doc.active, A.ellipse(cx, cy, 500, 500))
hole = A.ellipse(cx, cy, 500, 500)
v._set_view(1.0 / 16, QPointF(cx, cy)); settle()
st = frame()
check("annotations are drawn by the GPU layer (fill triangles and outline segments)",
      st.get("anno_vertices", 0) > 0 and st.get("anno_segments", 0) > 0 and item.stats.get("gpu") is True,
      (st.get("anno_vertices"), st.get("anno_segments")))
check("... the viewer paints no annotation tiles itself", item.stats.get("tiles") == 0 and not item._tiles)

# pixel test: with and without annotations at the same view, at whole and in-between zooms
dpr = v.devicePixelRatioF()
c = lay.color.lstrip("#")
fill = np.array([int(c[i:i + 2], 16) for i in (0, 2, 4)], np.float64)
alpha = annomesh.FILL_ALPHA
inner = poly.buffer(-60).difference(hole.buffer(60))          # well inside the fill, away from outlines
in_hole = hole.buffer(-60)


def sample_mask(img_w, img_h, region):
    """Screen pixels (row, col) whose slide position falls inside `region` (a grid of samples)."""
    tr = v.viewportTransform()
    pts = []
    for y in range(4, img_h - 4, 6):
        for x in range(4, img_w - 4, 6):
            sp = tr.inverted()[0].map(QPointF(x / dpr, y / dpr))
            pts.append((y, x, sp.x(), sp.y()))
    if not pts:
        return np.zeros((0, 2), int)
    arr = np.array(pts)
    inside = A.shapely.contains_xy(region, arr[:, 2], arr[:, 3])
    return arr[inside][:, :2].astype(int)


worst, worst_hole, n_px, zooms = 0.0, 0.0, 0, []
for zf in (1 / 16, 1 / 11.3, 1 / 8, 1 / 5.7, 1 / 4, 1 / 2.83, 1 / 2.05, 1 / 1.41):
    v._set_view(zf, QPointF(cx + 37.3, cy - 21.7)); settle()
    with_a = pixels(layer.grabFramebuffer())
    layer.annotations_visible = False
    without = pixels(layer.grabFramebuffer())
    layer.annotations_visible = True
    m = sample_mask(with_a.shape[1], with_a.shape[0], inner)
    if len(m):
        got = with_a[m[:, 0], m[:, 1]]
        under = without[m[:, 0], m[:, 1]]
        want = under * (1 - alpha) + fill * alpha
        worst = max(worst, float(np.abs(got - want).max()))
        n_px += len(m)
    mh = sample_mask(with_a.shape[1], with_a.shape[0], in_hole)
    if len(mh):
        worst_hole = max(worst_hole, float(np.abs(with_a[mh[:, 0], mh[:, 1]] - without[mh[:, 0], mh[:, 1]]).max()))
    zooms.append(round(zf * sl.base_mag, 2))
check("inside the shape every pixel is the slide tinted by the same amount, at every zoom (no seams, no "
      "missing squares)", n_px > 5000 and worst <= 3, f"largest difference {worst:.1f} over {n_px:,} pixels, zooms {zooms}")
check("the hole (cut out of the shape) stays clear at every zoom", worst_hole <= 1, worst_hole)
v._set_view(1 / 4, QPointF(cx, cy)); settle()
layer.grabFramebuffer().save(str(out / "annogpu_4x.png"))
v._set_view(1 / 20, QPointF(cx, cy)); settle()          # the whole shape in view, for its outline
img = layer.grabFramebuffer()
img.save(str(out / "annogpu_whole.png"))
px = pixels(img)
# along the outer edge: some pixels in the layer's color (the outline)
tr = v.viewportTransform()
edge_hits = 0
for (x0, y0), (x1, y1) in zip(list(poly.exterior.coords)[:-1], list(poly.exterior.coords)[1:]):
    for t in np.linspace(0.1, 0.9, 9):
        p = tr.map(QPointF(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t))
        X, Y = int(round(p.x() * dpr)), int(round(p.y() * dpr))
        if 2 <= X < px.shape[1] - 2 and 2 <= Y < px.shape[0] - 2:
            patch = px[Y - 2:Y + 3, X - 2:X + 3].reshape(-1, 3)
            if np.abs(patch - fill).sum(1).min() < 60:
                edge_hits += 1
check("the outline is drawn along the edges, in the layer's color", edge_hits >= 20, edge_hits)

# edits: only the changed polygon is split again; undo; hiding
split0 = item.meshes.split
doc.add(A.ellipse(cx + 2 * R, cy, 300, 300), "ellipse")
win.viewer.annotations.update(); wait(30)
st = frame()
check("drawing another shape sends the new triangles at once", st.get("anno_vertices", 0) > 0 and
      item.meshes.split - split0 == 1, item.meshes.split - split0)
n_v = st.get("anno_vertices")
QTest.keyClick(win, Qt.Key_Z, Qt.ControlModifier); wait(50)
st = frame()
check("Ctrl+Z takes it away on the GPU too", st.get("anno_vertices", 0) < n_v)
win.overlay_buttons["annotations"].setChecked(False); wait(30)
st = frame()
check("the Annotations button hides them", st.get("anno_vertices") == 0 and st.get("anno_segments") == 0)
win.overlay_buttons["annotations"].setChecked(True); wait(30)
lay.shown = False; doc.changed(rebuild=False); wait(30)
st = frame()
check("a hidden layer isn't drawn", st.get("anno_vertices") == 0)
lay.shown = True; doc.changed(rebuild=False); wait(30)
st = frame()
check("... and comes back when shown", st.get("anno_vertices", 0) > 0)
old = lay.color
lay.color = "#33dd55"; doc.changed(rebuild=False); wait(30); frame()
g = pixels(layer.grabFramebuffer())
check("a new layer color shows at once (no re-splitting)", item.meshes.split - split0 == 1 and
      layer._anno is not None and abs(float(layer._anno[0][0, 5]) - annomesh.FILL_ALPHA) < 1e-6 and
      abs(float(layer._anno[1][0, 5]) - 0xdd / 255) < 1e-3)
lay.color = old; doc.changed(rebuild=False); wait(30)

# frame cost while zooming and panning
ms, item_ms = [], []
t_start = time.perf_counter()
while time.perf_counter() - t_start < 3:
    t = time.perf_counter() - t_start
    f = 0.5 - 0.5 * math.cos(t / 3 * 2 * math.pi)
    v._set_view((1 / 16) * (16 / 1.5) ** f, QPointF(cx + 800 * math.sin(t), cy + 600 * math.cos(t)))
    v.viewport().repaint()
    st = frame()
    ms.append(st.get("ms", 0))
    item_ms.append(item.stats.get("ms", 0))
check("zooming and panning over the annotation: GPU-layer CPU time per frame stays small",
      statistics.median(ms) < 3, f"{statistics.median(ms):.2f} ms median")
check("... and the viewer spends almost nothing on annotations", statistics.median(item_ms) < 1,
      f"{statistics.median(item_ms):.2f} ms median")

# switching slides: the other slide's annotations (none) replace these
other = next(s for n in DATABASE for s in folder_slides(n) if s.name == "CMU-1-Small-Region.svs")
win.open_slide(other); wait(400); v.viewport().update(); wait(50)
st = frame()
check("another slide shows its own annotations (none here)", st.get("anno_vertices") == 0)
win.open_slide(sl); wait(400); v.viewport().update(); wait(50)
st = frame()
check("... and back again", st.get("anno_vertices", 0) > 0)

# ---- the CPU fallback: the viewer's own tiles (the GPU layer still draws the slide underneath)
item._gpu = lambda: None
item._tiles.clear(); item._zs = None
v._set_view(1 / 8, QPointF(cx, cy)); v.viewport().repaint(); wait(30)
inner_cpu = poly.buffer(-80).difference(hole.buffer(80))


def overlay_uniform():
    """The annotation item alone, painted as the viewer paints it, over nothing: inside the shape every
    pixel the same."""
    from PySide6.QtGui import QPainter
    from PySide6.QtWidgets import QStyleOptionGraphicsItem
    vp = v.viewport()
    q = QImage(round(vp.width() * dpr), round(vp.height() * dpr), QImage.Format_ARGB32_Premultiplied)
    q.setDevicePixelRatio(dpr)
    q.fill(0)
    p = QPainter(q)
    p.setWorldTransform(v.viewportTransform())
    opt = QStyleOptionGraphicsItem()
    opt.exposedRect = v.mapToScene(vp.rect()).boundingRect()
    item.paint(p, opt, vp)
    p.end()
    im = pixels(q)
    m = sample_mask(im.shape[1], im.shape[0], inner_cpu)
    if not len(m):
        return None, 0
    vals = im[m[:, 0], m[:, 1]]
    return int(np.abs(vals - np.median(vals, 0)).max()), len(m)


spread, n_cpu, waits = 0, 0, 0
v.tile_item.note_motion()
for zf in (1 / 8 * 1.13, 1 / 8 * 1.37, 1 / 8 * 1.71, 1 / 8 * 1.93, 1 / 8 * 2.6, 1 / 8 * 3.4, 1 / 8 * 5.1):
    v.tile_item.note_motion()
    v._set_view(zf, QPointF(cx + 11.3, cy - 7.9))
    v.viewport().repaint()
    waits += bool(item.stats.get("waiting"))
    d, n = overlay_uniform()
    if d is not None:
        spread, n_cpu = max(spread, d), n_cpu + n
check("CPU fallback while zooming: stretched tiles leave no seams and no missing squares (every pixel "
      "inside the same)", n_cpu > 2000 and spread <= 2, f"largest difference {spread} over {n_cpu:,} pixels")
check("... past 2x the new zoom's tiles were prepared in the background while the old ones showed", waits >= 1, waits)
wait(400); v.viewport().repaint()
check("... and they take over once the view stops", not item.stats.get("stretched") and not item.stats.get("waiting"),
      item.stats)
del item._gpu

print(f"{sum(o for _, o, _ in res)}/{len(res)} passed")
win.close()
sys.exit(0 if all(o for _, o, _ in res) else 1)
