"""Hidden check at 150 %: after a jump, tiles that appeared while the view moved are not hidden again
when it stops (the flicker). argv: project root."""
import os as _os
_os.environ.setdefault("DIVA_GPU", "0")   # tests the CPU drawing path (the fallback when the GPU fails)
import os, sys, tempfile, traceback
os.environ["QT_QPA_PLATFORM"] = "offscreen"; os.environ["QT_SCALE_FACTOR"] = "1.5"
os.environ["DIVA_DATA"] = tempfile.mkdtemp()
sys.path.insert(0, sys.argv[1])
errors = []
sys.excepthook = lambda *a: errors.append("".join(traceback.format_exception(*a)))
from PySide6.QtCore import QEventLoop, QTimer, QPointF
from PySide6.QtWidgets import QApplication
from workbench import slides as wsi, theme
from workbench.app import MainWindow
from workbench.viewer import DATABASE, folder_slides, TiledSlideItem


def wait(ms):
    loop = QEventLoop(); QTimer.singleShot(int(ms), loop.quit); loop.exec()


held_after_settle = []
_orig = TiledSlideItem._draw


def spy(self, painter, world, exposed, level, fade, dpr=1.0):
    out = _orig(self, painter, world, exposed, level, fade, dpr)
    if fade and getattr(self, "_watch", False):
        held_after_settle.append(self._wake is not None)
    return out


TiledSlideItem._draw = spy
app = QApplication([]); theme.apply(app)
win = MainWindow(); win.resize(1100, 700); win.show(); wait(300)
v = win.viewer; v.animate = False
t = v.tile_item
res = []
for name in ("CMU-1.svs", "CMU-3.svs"):
    sl = next(s for n in DATABASE for s in folder_slides(n) if s.name == name)
    win.open_slide(sl); wait(300); wsi.TILES.wait(); wait(100)
    for fx, fy, mag in ((0.3, 0.4, 10), (0.7, 0.6, 20), (0.5, 0.3, 5)):
        s = mag / sl.base_mag
        v.resetTransform(); v.scale(s, s); v.centerOn(QPointF(sl.width * fx, sl.height * fy)); v._zoom_changed()
        t.note_motion()
        for _ in range(12):                      # moving: cheap frames show tiles as they arrive
            v.viewport().repaint(); wait(25)
        wsi.TILES.wait(); wait(50)
        v.viewport().repaint()                   # still moving: everything visible is now shown
        held_after_settle.clear()
        t._watch = True
        t._settled()                             # the view stops
        for _ in range(4):
            v.viewport().repaint(); wait(30)
        t._watch = False
        res.append((f"{name} {mag}x: nothing hidden again after stopping", not any(held_after_settle)
                    and t.stats.get("missing") == 0, (held_after_settle, t.stats)))
res.append(("no errors", not errors, errors[:1]))
for r in res:
    print(("PASS " if r[1] else "FAIL ") + r[0] + (f"  [{r[2]}]" if len(r) > 2 and not r[1] else ""))
