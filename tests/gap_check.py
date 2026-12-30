"""Hidden check at 225 % scaling: no unpainted pixels inside the slide while tiles load; toolbars paint.
argv: project root."""
import os as _os
_os.environ.setdefault("DIVA_GPU", "0")   # tests the CPU drawing path (the fallback when the GPU fails)
import os, sys, tempfile, traceback
os.environ["QT_QPA_PLATFORM"] = "offscreen"; os.environ["QT_SCALE_FACTOR"] = "2.25"
os.environ["DIVA_DATA"] = tempfile.mkdtemp()
sys.path.insert(0, sys.argv[1])
from _start import ome_sample
errors = []
sys.excepthook = lambda *a: errors.append("".join(traceback.format_exception(*a)))
from PySide6.QtCore import QEventLoop, QTimer, QPointF, QPoint, QRectF
from PySide6.QtGui import QColor, QImage, QPainter, QRegion
from PySide6.QtWidgets import QApplication, QWidget
from workbench import slides as wsi, theme
from workbench.app import MainWindow
from workbench.viewer import DATABASE, folder_slides


def wait(ms):
    loop = QEventLoop(); QTimer.singleShot(int(ms), loop.quit); loop.exec()


app = QApplication([]); theme.apply(app)
win = MainWindow(); win.resize(700, 450); win.show(); wait(300)
v = win.viewer; v.animate = False
vp = v.viewport()
dpr = vp.devicePixelRatioF()
MAG = QColor(255, 0, 255).rgb()


def gaps():
    img = QImage(int(vp.width() * dpr), int(vp.height() * dpr), QImage.Format_RGB32)
    img.setDevicePixelRatio(dpr)
    img.fill(QColor(255, 0, 255))
    p = QPainter(img)
    vp.render(p, QPoint(), QRegion(), QWidget.DrawChildren)
    p.end()
    r = v.mapFromScene(QRectF(0, 0, v.slide.width, v.slide.height)).boundingRect().intersected(vp.rect())
    x0, y0 = int(r.left() * dpr) + 2, int(r.top() * dpr) + 2
    x1, y1 = int((r.right() + 1) * dpr) - 2, int((r.bottom() + 1) * dpr) - 2
    n = 0
    for y in range(max(0, y0), min(img.height(), y1), 3):
        for x in range(max(0, x0), min(img.width(), x1)):
            if img.pixel(x, y) == MAG:
                n += 1
    return n


res = [("running at 225 %", abs(dpr - 2.25) < 1e-6, dpr)]
worst = 0
frames = 0
for name in ("CMU-1.svs", "CMU-3.svs", ome_sample(1)):
    sl = next((s for n in DATABASE for s in folder_slides(n) if s.name == name), None)
    if sl is None:
        continue
    win.open_slide(sl); wait(300); wsi.TILES.wait(); wait(100)
    for fx, fy, mag in ((0.3, 0.4, 7.3), (0.6, 0.55, 13.7), (0.45, 0.5, 31.1), (0.7, 0.3, 3.3), (0.5, 0.6, 52.0)):
        s = mag / sl.base_mag
        v.resetTransform(); v.scale(s, s); v.centerOn(QPointF(sl.width * fx, sl.height * fy)); v._zoom_changed()
        for t in (1, 20, 60, 150, 400):
            wait(t)
            worst = max(worst, gaps()); frames += 1
        wsi.TILES.wait(); wait(250)
        worst = max(worst, gaps()); frames += 1
res.append((f"no unpainted pixels inside the slide ({frames} frames while loading)", worst == 0, worst))
b = win.huds[1]
img = b.grab().toImage()
c = QColor(img.pixel(img.width() // 2, 2 * int(dpr) + 3))
res.append(("toolbar paints its panel", abs(c.red() - 12) < 12, c.name()))
res.append(("toolbar has no mask", b.mask().isEmpty()))
res.append(("no errors", not errors, errors[:1]))
for r in res:
    print(("PASS " if r[1] else "FAIL ") + r[0] + (f"  [{r[2]}]" if len(r) > 2 and not r[1] else ""))
