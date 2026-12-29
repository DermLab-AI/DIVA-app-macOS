"""The viewer screenshot (bottom toolbar's camera button): saves what the viewer shows as a PNG in
Documents/DIVA/screenshots (here a temporary DIVA folder), at the screen's own resolution: the slide as
drawn (also on the GPU path), annotations, scale bar and slide label, but not the floating toolbars;
named after the slide, never overwriting; where it was taken recorded in the PNG.
argv: project root, output folder."""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, sys.argv[1])
out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(tempfile.mkdtemp())
out.mkdir(parents=True, exist_ok=True)
data = Path(tempfile.mkdtemp(prefix="diva_shot_"))
os.environ["DIVA_DATA"] = str(data)
import numpy as np  # noqa: E402
from PySide6.QtCore import QEvent, QEventLoop, QPoint, QPointF, Qt, QTimer  # noqa: E402
from PySide6.QtGui import QColor, QImage, QMouseEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from workbench import annotations as A  # noqa: E402
A.START_LAYERS = (("Tumor", "#e0524f"), ("Stroma", "#66bb6a"), ("Necrosis", "#f0a030"))   # written for slides that started with these
from workbench import theme  # noqa: E402
from workbench.app import MainWindow  # noqa: E402
from workbench.viewer import DATABASE, folder_slides  # noqa: E402

res = []


def check(name, ok, info=""):
    res.append((name, bool(ok), info))


def wait(ms):
    loop = QEventLoop(); QTimer.singleShot(max(0, int(ms)), loop.quit); loop.exec()


def arr(img):
    img = img.convertToFormat(QImage.Format_RGB888)
    h, w, bpl = img.height(), img.width(), img.bytesPerLine()
    return np.frombuffer(img.constBits(), np.uint8, bpl * h).reshape(h, bpl)[:, :w * 3].reshape(h, w, 3).astype(np.int16)


app = QApplication.instance() or QApplication([]); theme.apply(app)
win = MainWindow(); win.resize(1400, 900); win.show(); QTest.qWaitForWindowExposed(win); wait(300)
v = win.viewer; v.animate = False
sl = next(s for n in DATABASE for s in folder_slides(n) if s.name == "CMU-1-Small-Region.svs")
win.open_slide(sl); wait(600)
v.fit(); wait(1500)
mode = "GPU" if v.gpu_active() else "CPU"

btn = getattr(win, "screenshot_button", None)
bottom = win.huds[1]
check("the bottom toolbar has a screenshot button", btn is not None and btn.parent() is bottom and
      btn.toolTip().startswith("Screenshot"))

# an annotation to see in the shot: a rectangle drawn with the rectangle tool
rect_btn = next(b for b in win.tool_buttons if b.toolTip().startswith("Rectangle"))
rect_btn.click(); wait(20)
vw, vh = v.viewport().width(), v.viewport().height()
a, b = QPoint(int(vw * 0.40), int(vh * 0.40)), QPoint(int(vw * 0.55), int(vh * 0.55))
QTest.mousePress(v.viewport(), Qt.LeftButton, Qt.NoModifier, a)
for i in range(1, 11):
    p = a + (b - a) * (i / 10)
    QApplication.sendEvent(v.viewport(), QMouseEvent(QEvent.MouseMove, QPointF(p), v.viewport().mapToGlobal(QPointF(p)),
                                                     Qt.NoButton, Qt.LeftButton, Qt.NoModifier))
QTest.mouseRelease(v.viewport(), Qt.LeftButton, Qt.NoModifier, b); wait(400)
doc = win.tools.annotate.doc
check("(a rectangle was drawn for the test)", doc.layers and doc.layers[doc.active].annos)

btn.click(); wait(100)
shots = sorted((data / "screenshots").glob("*.png"))
check("clicking it saves one PNG in the DIVA folder's screenshots folder, named after the slide",
      len(shots) == 1 and shots[0].name.startswith("CMU-1-Small-Region "), [s.name for s in shots])
img = QImage(str(shots[0])) if shots else QImage()
rgb, valid, dpr = v.view_image()
check("... at the screen's own resolution (the viewport's size in device pixels)",
      not img.isNull() and (img.height(), img.width()) == rgb.shape[:2], (img.width(), img.height(), rgb.shape))
s = arr(img)
img.save(str(out / "screenshot.png"))

# the slide shows (on the GPU path it is drawn by a separate layer under the viewport)
ys, xs = np.nonzero(valid)
cy, cx = int(ys.mean()), int(xs.mean())
patch = (slice(cy - 40, cy + 40), slice(int(xs.min()) + 10, int(xs.min()) + 90))
diff = float(np.abs(s[patch] - rgb[patch]).mean())
check(f"the slide shows, as on screen ({mode} drawing)", diff < 6, round(diff, 1))

# the rectangle's outline shows
x0, y0, x1, y1 = (round(c * dpr) for c in (a.x(), a.y(), b.x(), b.y()))
edge = np.concatenate([s[y0 - 1:y0 + 2, x0:x1].reshape(-1, 3), s[y1 - 1:y1 + 2, x0:x1].reshape(-1, 3)])
plain = np.concatenate([rgb[y0 - 1:y0 + 2, x0:x1].reshape(-1, 3), rgb[y1 - 1:y1 + 2, x0:x1].reshape(-1, 3)])
d = float(np.abs(edge - plain).mean())
check("annotations show (the rectangle's outline)", d > 15, round(d, 1))

# the slide label sticker shows (upper left)
lr = v.label_rect()
if lr is not None:
    L = (slice(round(lr.top() * dpr) + 4, round(lr.bottom() * dpr) - 4), slice(round(lr.left() * dpr) + 4, round(lr.right() * dpr) - 4))
    d = float(np.abs(s[L] - rgb[L]).mean())
    check("the slide label shows", d > 10, round(d, 1))
else:
    check("the slide label shows", False, "no label rect")

# the floating toolbars don't: where the bottom toolbar is, the shot matches the view without it
g = bottom.geometry().translated(-v.viewport().x(), -v.viewport().y())
B = (slice(round(g.top() * dpr) + 3, round(g.bottom() * dpr) - 3), slice(round(g.left() * dpr) + 3, round(g.right() * dpr) - 3))
row = s.shape[0] // 2                                             # the canvas color: the left edge's middle, off the
bg = s[row, 2] if not valid[row, 2] else np.array(QColor(theme.BG_DEEP).getRgb()[:3], np.int16)   # slide
expect = np.where(valid[..., None], rgb, bg)                     # the slide where it is, the dark canvas elsewhere
check("(the bottom toolbar is showing, over the viewport)", bottom.isVisible() and v.viewport().rect().contains(g),
      (g, v.viewport().rect()))
# over the slide, the toolbar's opaque near-black panel would replace the tissue and glass
on = valid[B]
hud = np.array(QColor(theme.HUD_BG).getRgb()[:3], np.int16)
panel = float((np.abs(s[B] - hud).max(-1) <= 8)[on].mean()) if on.any() else 1.0
d_view = float(np.abs(s[B] - expect[B]).mean(-1)[on].mean()) if on.any() else 99.0
check("the floating toolbars are left out (where the bottom toolbar is, the shot is the slide, not its panel)",
      on.mean() > 0.3 and panel < 0.01 and d_view < 25, (round(on.mean(), 2), round(panel, 3), round(d_view, 1)))

check("the PNG records where it was taken (slide, center, zoom, scale)",
      img.text("Slide").endswith("CMU-1-Small-Region.svs") and img.text("Center (slide px)") and img.text("Magnification")
      and img.text("Microns per image pixel"), {k: img.text(k) for k in img.textKeys()})

btn.click(); wait(100)
shots = sorted((data / "screenshots").glob("*.png"))
check("a second shot doesn't overwrite the first", len(shots) == 2, [s.name for s in shots])

v.unload(); wait(50)
check("with no slide open, nothing is saved", win.save_screenshot() is None and len(list((data / "screenshots").glob("*.png"))) == 2)

for name, ok, info in res:
    print(("PASS " if ok else "FAIL ") + name + (f"  [{info}]" if info and not ok else f"  [{info}]" if info else ""))
print(f"{sum(o for _, o, _ in res)}/{len(res)} passed ({mode} drawing)")
win.close()
sys.exit(0 if all(o for _, o, _ in res) else 1)
