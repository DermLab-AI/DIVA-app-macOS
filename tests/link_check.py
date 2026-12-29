"""Registered slides side by side (Open registered slides; linked.py, link_panes.py): pane layouts; the slide list's
entry; an alignment whose answer is known (a small slide and a copy of it turned 90°, written here, with the
alignment's point grids made from that turn, so no VALIS); one tab, the panes on the one GPU layer, the turned copy
shown upright with the same pixels as the reference beside it; the crosshair; dragging and the wheel in the other pane
move both; a click makes it the active one at the same place; its tiles load; 3 and 4 slides (3 across, 2x2); a slide
already open keeps its tab; each slide's own tab (clicking one makes its pane active; closing one leaves the others side
by side); End side by side; another tab and back; the report's button; no GPU drawing; frame cost while panning;
closing. About 40 s.
argv: project root."""
import io
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, sys.argv[1])
os.environ["DIVA_DATA"] = str(Path(tempfile.mkdtemp(prefix="diva_link_")))     # never Documents/DIVA
import numpy as np  # noqa: E402
import tifffile  # noqa: E402
from PySide6.QtCore import QEvent, QEventLoop, QPoint, QPointF, Qt, QTimer  # noqa: E402
from PySide6.QtGui import QWheelEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from workbench import align, linked, slides as wsi, theme, widgets as WG  # noqa: E402
from workbench.app import MainWindow  # noqa: E402
from workbench.viewer import DATABASE, folder_slides  # noqa: E402
from leave import leave  # noqa: E402

res = []


def check(name, ok, info=""):
    res.append((name, bool(ok), info))


def wait(ms):
    loop = QEventLoop(); QTimer.singleShot(max(0, int(ms)), loop.quit); loop.exec()


def wait_for(cond, limit=6.0):
    t0 = time.time()
    while time.time() - t0 < limit:
        if cond():
            return True
        wait(50)
    return cond()


# ---- pane layouts
check("layout: 2 and 3 slides side by side, 4 in 2x2, 5-6 three across in two rows",
      linked.grid(2) == (2, 1) and linked.grid(3) == (3, 1) and linked.grid(4) == (2, 2) and linked.grid(5) == (3, 2)
      and linked.grid(6) == (3, 2), [linked.grid(n) for n in (2, 3, 4, 5, 6)])
r4 = linked.pane_rects(4, 1000, 600)
check("... panes tile the viewer without gaps or overlaps",
      [r.getRect() for r in r4] == [(0, 0, 500, 300), (500, 0, 500, 300), (0, 300, 500, 300), (500, 300, 500, 300)]
      and sum(r.width() for r in linked.pane_rects(3, 1001, 600)) == 1001, [r.getRect() for r in r4])
check("... the scale bar's pane: bottom left", linked.bottom_left(2) == 0 and linked.bottom_left(4) == 2
      and linked.bottom_left(5) == 3)

app = QApplication.instance() or QApplication([]); theme.apply(app)
win = MainWindow(); win.resize(1400, 900); win.show(); QTest.qWaitForWindowExposed(win); wait(300)
v = win.viewer
wait_for(lambda: v.gpu_active(), 5)
if not v.gpu_active():
    print("SKIP side by side: GPU drawing isn't working here")
    sys.stdout.flush()
    leave(0)
by_name = {s.name: s for n in DATABASE for s in folder_slides(n)}
A = by_name["CMU-1-Small-Region.svs"]
A.open()
W, H, mpp = A.width, A.height, A.mpp
tmp = Path(tempfile.mkdtemp(prefix="diva_link_files_"))

# a copy turned 90° clockwise: its (x, y) is the reference's (y, H - x)
rw, rh, data = A._read_stored(0, 0, 0, W, H, False)
rgb = np.frombuffer(data, np.uint8).reshape(rh, rw, 4)[:, :, 2::-1]
rot = np.ascontiguousarray(np.rot90(rgb, k=-1))
turned = tmp / "Small-Region-turned.ome.tiff"
with tifffile.TiffWriter(turned, bigtiff=True, ome=True) as tif:
    tif.write(rot, tile=(256, 256), photometric="rgb", subifds=1, resolutionunit="CENTIMETER",
              resolution=(1e4 / mpp, 1e4 / mpp),
              metadata={"axes": "YXS", "PhysicalSizeX": mpp, "PhysicalSizeXUnit": "µm", "PhysicalSizeY": mpp,
                        "PhysicalSizeYUnit": "µm"})
    tif.write(rot[::2, ::2].copy(), tile=(256, 256), photometric="rgb", subfiletype=1, metadata=None)
copies = []
for k in (1, 2):
    c = tmp / f"Small-Region-copy{k}.svs"
    shutil.copyfile(A.path, c)
    copies.append(c)


def grids(w, h, f):
    xs, ys = np.linspace(0, w, 9), np.linspace(0, h, 11)
    X, Y = np.meshgrid(xs, ys)
    return xs, ys, np.stack(f(X, Y), -1)


def make_alignment(paths):
    """An alignment of A (the reference) with these files: the turned copy by its turn, plain copies unmoved."""
    d, infos, pairs = {}, [{"key": align.slide_key(A), "name": A.name, "path": str(A.path)}], []
    for i, p in enumerate(paths, 1):
        s = wsi.RealSlide(p)
        s.open()
        if p == turned:
            to_ref, from_ref = (lambda x, y: (y, H - x)), (lambda x, y: (H - y, x))
        else:
            to_ref = from_ref = (lambda x, y: (x, y))
        d[f"g{i}_xs"], d[f"g{i}_ys"], d[f"g{i}_to_ref"] = grids(s.width, s.height, to_ref)
        d[f"ref_xs{i}"], d[f"ref_ys{i}"], d[f"ref_to_g{i}"] = grids(W, H, from_ref)
        infos.append({"key": align.slide_key(s), "name": s.name, "path": str(p)})
        pairs.append({"index": i, "key": infos[-1]["key"], "name": s.name, "median": 0.1, "p90": 0.2, "n": 10})
    buf = io.BytesIO()
    np.savez(buf, **d)
    store = win.align.store
    a = store.start(infos, {})
    store.finish(a["id"], {"pairs": pairs, "seconds": {}, "total": 1.0}, buf.getvalue())
    return a


# ---- the slide list's entry
shown = []
orig = WG._menu


class _NoMenu:
    def exec(self, *a, **k):
        return None


def menu_for(slide):
    WG._menu = lambda parent, entries, say: (shown.append({e[0]: (e[2] if len(e) > 2 else True) for e in entries if e}),
                                             _NoMenu())[1]
    lst = win.slides.list
    target = next((lst.item(i) for i in range(lst.count()) if lst.item(i).data(Qt.UserRole) is slide), lst.item(0))
    lst.clearSelection()
    target.setSelected(True)
    win.slides._slide_menu(lst.visualItemRect(target).center())
    WG._menu = orig
    return shown[-1] if shown else {}


before = menu_for(A).get("Open registered slides")
a2 = make_alignment([turned])
after = menu_for(A).get("Open registered slides")
check("right-click: Open registered slides grayed out until the slide is aligned", before is False and after is True,
      (before, after))

# ---- opening: one tab, two panes on the one GPU layer
win.open_registered(A)
g = v.link
wait_for(lambda: v.gpu.stats.get("panes") == 2 and min(v.gpu.stats.get("pane_quads", [0])) > 1, 8)
rects = v.pane_rects()
check("opens: both slides, A active, its view in the left pane only",
      g is not None and len(g.slides) == 2 and win._tab_count() == 2 and win.active is A and g.active == 0
      and v.viewport().geometry() == rects[0] and rects[1].left() == rects[0].right() + 1,
      (win._tab_count(), v.viewport().geometry().getRect(), [r.getRect() for r in rects]))
tab_of = lambda s: win.doc_tabs[id(s)]  # noqa: E731
check("... each slide has its own tab above the viewer; the active pane's is underlined",
      tab_of(A) is not tab_of(g.slides[1]) and tab_of(A).name == A.name and tab_of(g.slides[1]).name == turned.name
      and tab_of(A).active and not tab_of(g.slides[1]).active, [s.name for s in win.open_slides])
check("... one GPU layer over both panes draws both (tiles in each)",
      v.gpu.geometry() == v.rect() and v.gpu.stats.get("panes") == 2 and min(v.gpu.stats["pane_quads"]) > 1,
      v.gpu.stats.get("pane_quads"))
t1 = v.pane_transform(1)
s0 = v.transform().m11()
check("... the turned copy's pane is turned back 90° at the same magnification",
      abs(t1.m11()) < 1e-6 and abs(t1.m22()) < 1e-6 and abs(t1.m21() - s0) < 1e-6 * s0
      and abs(t1.m12() + s0) < 1e-6 * s0, (t1.m11(), t1.m12(), t1.m21(), t1.m22(), s0))

# same pixels: at one screen pixel per slide pixel, the middles of both panes show the same tissue the same way up
dpr = v.devicePixelRatioF()
v._set_view(1.0 / dpr, QPointF(W * 0.45, H * 0.55))
wait(300)
loaded = wait_for(lambda: not v.gpu.stats.get("more") and all(
    wsi.TILES.key(s, lv, c, r, ic) in wsi.TILES.cache for s, p, lv, c, r, ic in v._pane_requests() if p == wsi.VISIBLE), 10)
wait(400)
fb = v.gpu.grabFramebuffer()
sc = fb.width() / v.gpu.width()


def crop(rect, side=240):
    """The middle of a pane in the frame (placed as the GPU layer places panes: their corner rounded)."""
    x = round(rect.x() * sc) + round(rect.width() * sc / 2) - side // 2
    y = round(rect.y() * sc) + round(rect.height() * sc / 2) - side // 2
    img = fb.copy(x, y, side, side).convertToFormat(fb.Format.Format_RGB32)
    return np.frombuffer(img.constBits(), np.uint8).reshape(side, side, 4)[:, :, :3].astype(np.int16)


p0, p1 = crop(rects[0]), crop(rects[1])
diff = float(np.abs(p0 - p1).mean())
check("... the same tissue at the same place, the same way up: the panes' middles match pixel for pixel",
      loaded and diff < 3.0 and p0.std() > 15, f"mean difference {diff:.2f} of 255, tissue spread {p0.std():.1f}")

# the crosshair: the mouse over one pane shows where it is in the other
vp = v.viewport()
from PySide6.QtGui import QMouseEvent  # noqa: E402
QApplication.sendEvent(vp, QMouseEvent(QEvent.MouseMove, QPointF(100, 150), QPointF(vp.mapToGlobal(QPoint(100, 150))),
                                       Qt.NoButton, Qt.NoButton, Qt.NoModifier))
wait(50)
pt = v.mapToScene(QPoint(100, 150))
cur = g.cursor
mapped = g.map_point(0, 1, pt) if cur else None
check("crosshair: the mouse over A marks the same tissue in the turned copy",
      cur is not None and cur[0] == 0 and abs(mapped.x() - (H - pt.y())) < 1e-6 and abs(mapped.y() - pt.x()) < 1e-6,
      (cur, mapped))

# dragging in the other pane pans both; no switch
ov = v._pane_widgets[1]
centre = lambda: v.mapToScene(vp.rect().center())  # noqa: E731
c0 = centre()
start = QPoint(ov.width() // 2, ov.height() // 2 + 120)
QTest.mousePress(ov, Qt.LeftButton, Qt.NoModifier, start)
for k in range(1, 7):
    QTest.mouseMove(ov, start + QPoint(10 * k, 0))
    wait(16)
QTest.mouseRelease(ov, Qt.LeftButton, Qt.NoModifier, start + QPoint(60, 0))
wait(100)
c1 = centre()
check("dragging the other pane pans both, by the same screen distance (no switch)",
      win.active is A and abs((c0.x() - c1.x()) * v.transform().m11() - 60) <= 1.5 and abs(c0.y() - c1.y()) < 2,
      ((c0.x() - c1.x()) * v.transform().m11(), c0.y() - c1.y()))

# the wheel in the other pane zooms both, at the tissue under the pointer
inv1 = lambda: v.pane_transform(1).inverted()[0]  # noqa: E731
at = QPointF(ov.width() * 0.3, ov.height() * 0.4)
local = lambda: inv1().map(at + QPointF(ov.pos()))  # noqa: E731
under0, m0 = local(), v.transform().m11()
ev = QWheelEvent(at, QPointF(ov.mapToGlobal(at.toPoint())), QPoint(0, 0), QPoint(0, 120), Qt.NoButton,
                 Qt.NoModifier, Qt.NoScrollPhase, False)
QApplication.sendEvent(ov, ev)
wait(500)
under1, m1 = local(), v.transform().m11()
drift = ((under1.x() - under0.x()) ** 2 + (under1.y() - under0.y()) ** 2) ** 0.5 * m1
check("the wheel in the other pane zooms both, the tissue under the pointer staying put",
      m1 > m0 * 1.15 and drift < 2.5 and win.active is A, f"zoom {m0:.3f} -> {m1:.3f}, drift {drift:.2f} screen px")

# a click (no drag) makes the other pane active, at the same place and magnification
t1 = v.pane_transform(1)
mid1 = t1.inverted()[0].map(QPointF(rects[1].center()))
B = g.slides[1]
QTest.mouseClick(ov, Qt.LeftButton, Qt.NoModifier, QPoint(ov.width() // 2, ov.height() // 2))
wait(400)
c = v.mapToScene(vp.rect().center())
check("a click on the other pane makes it the active one: its slide in the view, the tools there",
      win.active is B and v.slide is B and g.active == 1 and v.viewport().geometry() == v.pane_rects()[1]
      and tab_of(B).active and not tab_of(A).active, (win.active.name, v.viewport().geometry().getRect()))
check("... at the same place and magnification it showed",
      abs(c.x() - mid1.x()) < 1.5 and abs(c.y() - mid1.y()) < 1.5 and abs(v.transform().m11() - m1) < 1e-6 * m1,
      ((c.x() - mid1.x(), c.y() - mid1.y()), v.transform().m11(), m1))
t0 = v.pane_transform(0)
check("... and A now follows it, turned the other way",
      abs(t0.m11()) < 1e-6 and abs(t0.m12() - m1) < 1e-6 * m1 and abs(t0.m21() + m1) < 1e-6 * m1,
      (t0.m11(), t0.m12(), t0.m21(), t0.m22()))

# a slide's tab makes its pane active, side by side stays
tab_of(A).clicked.emit()
wait(300)
ok_a = v.link is g and win.active is A and g.active == 0 and v.viewport().geometry() == v.pane_rects()[0]
tab_of(B).clicked.emit()
wait(300)
check("clicking a slide's tab makes its pane the active one; side by side stays",
      ok_a and v.link is g and win.active is B and g.active == 1 and tab_of(B).active)

# the other pane's tiles load, though only this view asks: jump somewhere new, zoomed in
v._set_view(2.0 / dpr, QPointF(B.width * 0.3, B.height * 0.7))
want = lambda: [r for r in v._pane_requests() if r[1] == wsi.VISIBLE]  # noqa: E731
ok = wait_for(lambda: want() and all(wsi.TILES.key(s, lv, cc, rr, ic) in wsi.TILES.cache
                                      for s, p, lv, cc, rr, ic in want()), 8)
check("the other pane's sharp tiles load (not canceled by the active view's loading)", ok,
      f"{sum(wsi.TILES.key(s, lv, cc, rr, ic) in wsi.TILES.cache for s, p, lv, cc, rr, ic in want())}/{len(want())}")

# frame cost while panning
v._set_view(0.5 / dpr, QPointF(B.width * 0.5, B.height * 0.5))
wait(800)
ms, gaps, last = [], [], time.perf_counter()
for k in range(40):
    hbar = v.horizontalScrollBar()
    hbar.setValue(hbar.value() + (6 if k < 20 else -6))
    wait(16)
    now = time.perf_counter()
    gaps.append((now - last) * 1000)
    last = now
    ms.append(v.gpu.stats.get("ms", 0.0))
check("panning two panes: a frame costs the GPU layer a few ms, no stall",
      float(np.median(ms)) < 6.0 and max(gaps) < 200, f"median {np.median(ms):.2f} ms, longest gap {max(gaps):.0f} ms")

# another tab and back
win.open_slide(by_name["CMU-1.svs"])
wait(300)
check("another slide's tab: one slide again, the whole viewer",
      v.link is None and v.viewport().geometry() == v.rect() and v.gpu.geometry() == v.viewport().geometry())
win.activate(B)
wait(300)
check("... back to B's tab: both panes again, B active",
      v.link is g and win.active is B and g.active == 1 and v.viewport().geometry() == v.pane_rects()[1])

# the report's button, and opening what's already open
win.align.show_report(a2)
rep = win.align.report
check("the alignment report has Open registered slides", rep is not None and rep.open_btn.isEnabled())
n_tabs = win._tab_count()
rep.open_btn.click()
wait(200)
check("... opening what's already open shows it again (no new tabs)", win._tab_count() == n_tabs and v.link is g)
rep.close()

# closing one slide's tab: the other stays open, alone
win.close_slide(A)
wait(200)
check("closing one slide's tab: the other stays open, alone, the viewer whole again",
      not win.links and A not in win.open_slides and B in win.open_slides and win.active is B and v.link is None
      and v.viewport().geometry() == v.rect(), [s.name for s in win.open_slides])

# slides already open keep their tabs
win.open_slide(A)
wait(300)
n_before = win._tab_count()
win.open_registered(A)
wait(500)
check("slides already open keep their tabs (no new ones), side by side again",
      v.link is not None and win._tab_count() == n_before and sum(s is A for s in win.open_slides) == 1,
      (n_before, win._tab_count()))
win._unlink(v.link)
wait(200)
check("End side by side: both stay open in their tabs, one at a time again",
      not win.links and v.link is None and A in win.open_slides and B in win.open_slides and win.active is A)
[win.close_slide(s) for s in list(win.open_slides)]

# 3 slides across, 4 in 2x2
a3 = make_alignment([turned, copies[0]])
win.open_registered(A)
wait_for(lambda: v.gpu.stats.get("panes") == 3 and min(v.gpu.stats.get("pane_quads", [0])) > 1, 8)
r3 = v.pane_rects()
check("3 slides: three panes side by side, all drawn",
      len(r3) == 3 and len({r.top() for r in r3}) == 1 and min(v.gpu.stats["pane_quads"]) > 1,
      ([r.getRect() for r in r3], v.gpu.stats.get("pane_quads")))
win.close_slide(v.link.slides[2])
wait(300)
check("... closing one of three: the other two stay side by side, the active one still active",
      v.link is not None and len(v.link.slides) == 2 and win.active is A and len(v.pane_rects()) == 2
      and wait_for(lambda: v.gpu.stats.get("panes") == 2, 3))
[win.close_slide(s) for s in list(win.open_slides)]
a4 = make_alignment([turned, copies[0], copies[1]])
win.open_registered(A)
wait_for(lambda: v.gpu.stats.get("panes") == 4 and min(v.gpu.stats.get("pane_quads", [0])) > 1, 8)
r4 = v.pane_rects()
mid = v.pane_transform(3)
check("4 slides: 2x2, all drawn; the unmoved copies follow unturned",
      len(r4) == 4 and len({r.top() for r in r4}) == 2 and min(v.gpu.stats["pane_quads"]) > 1
      and abs(mid.m12()) < 1e-9 and abs(mid.m11() - v.transform().m11()) < 1e-6,
      ([r.getRect() for r in r4], v.gpu.stats.get("pane_quads")))
check("... the scale bar in the bottom-left pane only",
      v.link.active != linked.bottom_left(4) and 2 in v._pane_widgets)
[win.close_slide(s) for s in list(win.open_slides)]

# ---- annotations onto aligned slides (the turned copy: the reference's (x, y) is its (H - y, x))
import shapely  # noqa: E402
from workbench import annotations as anno  # noqa: E402
a5 = make_alignment([turned])
pm = align.PointMap(win.align.store.data(a5["id"]))
box = shapely.box(100, 200, 400, 300)
want = shapely.box(H - 300, 100, H - 200, 400)
got = pm.map_shape(0, 1, box)
check("a shape maps onto the aligned slide: the same tissue (turned with it)",
      got.symmetric_difference(want).area < 1e-6 * want.area and pm.map_shape(1, 0, got).symmetric_difference(box).area < 1e-6 * box.area,
      got.wkt[:80])
win.open_registered(A)
wait(300)
T = v.link.slides[1]
src = win.annotation_doc(A)
src.record("test shapes")
lay = anno.Layer("Tumor", "#e05050")
lay.annos += [anno.Annotation(shapely.box(100, 200, 400, 300), "rectangle"),
              anno.Annotation(anno.ellipse(800, 600, 120, 60), "ellipse")]
src.layers.append(lay)
src.active = len(src.layers) - 1
src.changed()
win._show_doc(src)
entries = {e[0]: (e[2] if len(e) > 2 else True) for e in win.tools.annotate.layer_menu_entries() if e}
check("the layer menu has Copy layer to aligned slides (enabled: the slide is aligned)",
      entries.get("Copy layer to aligned slides") is True, entries.get("Copy layer to aligned slides"))
said = []
keep_notify = win.notify
win.notify = lambda text, *a: said.append(text)
win.tools.annotate.copyAligned.emit([(lay, x) for x in lay.annos])
win.notify = keep_notify
dst = win.annotation_doc(T)
tl = next((l for l in dst.layers if l.name == "Tumor"), None)
check("... copies the layer onto the turned slide: same name and color, on the same tissue, as polygons",
      tl is not None and tl.color == "#e05050" and len(tl.annos) == 2 and tl.annos[0].kind == "polygon"
      and tl.annos[0].geom.symmetric_difference(want).area < 1e-6 * want.area
      and abs(tl.annos[1].geom.area - lay.annos[1].geom.area) < 1e-3 * lay.annos[1].geom.area
      and said and said[-1].startswith("Copied 2 shapes"), said)
win.copy_to_aligned(A, [(lay, lay.annos[0])])
check("... again: into the same layer (no new one), one undo step on that slide",
      sum(l.name == "Tumor" for l in dst.layers) == 1 and len(tl.annos) == 3
      and (dst.undo() or True) and len(tl.annos) == 2, len(tl.annos))
sel_entries = {e[0]: (e[2] if len(e) > 2 else True) for e in win.shape_menu_entries(0, 0) if e} \
    if win.tools.annotate.table.selectAll() or True else {}
check("selected shapes' right-click menu: Copy to aligned slides",
      sel_entries.get("Copy to aligned slides") is True, list(sel_entries)[:12])
from workbench import anno_manager as AM  # noqa: E402
mgr = AM.AnnotationManager([A], win, win)
mgr.select_named("Tumor")
n_layers = len(dst.layers)
mgr.copy_to_slides([T])
new = dst.layers[-1] if len(dst.layers) > n_layers else None
check("Annotations window, Copy to slides: aligned slides get the shapes mapped through the alignment",
      new is not None and new.annos and new.annos[0].geom.symmetric_difference(want).area < 1e-6 * want.area
      and "alignment" in mgr.status.text(), mgr.status.text())
mgr.close()
[win.close_slide(s) for s in list(win.open_slides)]

# no GPU drawing: grayed out, and refused with a message
v.gpu.ok = False
said = []
orig_notify = win.notify
win.notify = lambda text, *a: said.append(text)
greyed = menu_for(A).get("Open registered slides") is False
win.open_registered(A)
win.notify = orig_notify
v.gpu.ok = True
check("without GPU drawing: grayed out; asked anyway, a message and nothing opens",
      greyed and v.link is None and said and "GPU" in said[-1], said)

for n, ok, info in res:
    print(("PASS " if ok else "FAIL ") + n + (f"  [{info}]" if info not in ("", None) else ""))
print(f"{sum(ok for _, ok, _ in res)}/{len(res)} passed")
shutil.rmtree(tmp, ignore_errors=True)
sys.stdout.flush()
leave(0)
