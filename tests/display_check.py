"""Display levels (the Display histograms panel: black, gamma, white per RGB channel), in the running app.
Checks: the levels maths (lookup table, fit, file round trip); the GPU picture equals the stored picture
through the lookup table, all channels and one channel alone; tiles in memory unchanged; the overview
follows; the panel (tissue-only histogram; Mixed fields and handles moving the picked channels together;
track click, double-click; channel buttons; Reset of the picked channels, Reset all; saved settings
listed); ICC and levels exclusive both ways (histogram grayed, paused levels marked on the button);
remembered between sessions (ICC starts off, the panel open where it was left); the CPU path draws the
same. Puts back the remembered settings it found.
argv: project root, output folder."""
import json
import os
import sys
import tempfile
import traceback
from pathlib import Path

sys.path.insert(0, sys.argv[1])
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(tempfile.mkdtemp())
OUT.mkdir(exist_ok=True)
os.environ.setdefault("DIVA_DATA", tempfile.mkdtemp(prefix="diva_display_"))
errors = []
sys.excepthook = lambda *a: errors.append("".join(traceback.format_exception(*a)))

import numpy as np  # noqa: E402
from workbench import gpu as gpu_mod  # noqa: E402
gpu_mod.choose_adapter()
from PySide6.QtCore import QEventLoop, QPoint, QRectF, Qt, QTimer  # noqa: E402
from PySide6.QtGui import QImage  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

app = QApplication([])
from workbench import dialogs, display, slides as wsi, theme  # noqa: E402
from workbench.display import Levels  # noqa: E402

KEY = "display/levels"
KEYS = (KEY, "display/panel_pos", "display/panel_open", "display/panel_size")
saved_settings = {k: dialogs.settings().value(k, None) for k in KEYS}
for k in KEYS:
    dialogs.settings().remove(k)

from workbench.app import MainWindow  # noqa: E402
from workbench.viewer import DATABASE, folder_slides  # noqa: E402

theme.apply(app)
res = []


def check(name, ok, info=""):
    res.append((name, bool(ok), info))


def wait(ms):
    loop = QEventLoop(); QTimer.singleShot(int(ms), loop.quit); loop.exec()


def arr(img):
    img = img.convertToFormat(QImage.Format_RGB32)
    h, w, bpl = img.height(), img.width(), img.bytesPerLine()
    a = np.frombuffer(img.constBits(), np.uint8, count=h * bpl).reshape(h, bpl)[:, :w * 4].reshape(h, w, 4)
    return a[..., [2, 1, 0]].astype(np.int16)                 # R, G, B


def through(a, lv):
    t = lv.lut()
    return np.stack([t[c][a[..., c]] for c in range(3)], -1).astype(np.int16)


try:
    # ---- the maths
    lv = Levels()
    check("identity: lookup table is 0..255, no change", lv.is_identity() and all((lv.lut()[c] == np.arange(256)).all() for c in range(3)))
    lv = Levels((20, 0, 0), (0.5, 1, 2), (200, 255, 128))
    t = lv.lut()
    check("lookup table: black -> 0, white -> 255, gamma bends the middle",
          t[0][20] == 0 and t[0][200] == 255 and t[0][110] == round(255 * 0.5 ** 0.5) and t[2][64] == round(255 * 0.25)
          and (t[1] == np.arange(256)).all(), (t[0][110], t[2][64]))
    check("white kept above black, gamma kept in range", Levels((100,) * 3, (9,) * 3, (50,) * 3).key()
          == ((100,) * 3, (5.0,) * 3, (101,) * 3))
    hist = np.zeros(256, np.int64); hist[10] = 5; hist[40:200] = 1000; hist[250] = 5
    check("fit (kept for later): 0.1 % clipped, or the extremes", display.fit(hist, 0.001) == (40, 199) and display.fit(hist, 0.0) == (10, 250),
          (display.fit(hist, 0.001), display.fit(hist, 0.0)))
    f = Path(tempfile.mkdtemp()) / "x.json"
    display.save_file(lv, f)
    check("settings file round trip", display.load_file(f) == lv)
    img = QImage(64, 32, QImage.Format_RGB32)
    img.fill(0xFF3C6E9B)
    out = arr(display.apply(img, t))[0, 0]
    check("CPU lookup applies per channel", tuple(out) == (t[0][0x3C], t[1][0x6E], t[2][0x9B]), tuple(out))
    s0 = Levels((60, 0, 0), (2.0, 1.0, 1.0))
    check("moving picked channels together keeps their differences",
          display.shift(s0, [0, 1, 2], 0, "black", 80).black == [80, 20, 20]
          and display.shift(s0, [0, 1], 0, "gamma", 1.0).gamma == [1.0, 0.5, 1.0])

    # ---- the app
    win = MainWindow(); win.resize(1400, 860); win.move(0, 0); win.show(); win.raise_()
    wait(500)
    v = win.viewer; v.animate = False
    sl = next(s for n in DATABASE for s in folder_slides(n) if s.name == "CMU-1.svs")
    win.open_slide(sl); wait(300)
    for _ in range(40):
        if v.gpu_active():
            break
        wait(50)
    check("GPU drawing", v.gpu_active(), v.gpu_error)
    check("starts with ICC on and no levels", win.icc_button.isChecked() and v.tile_item.levels is None)
    has_icc = sl.has_icc()
    print("CMU-1 has ICC:", has_icc, flush=True)
    win._set_icc_quietly(False)
    wsi.TILES.wait(); wait(400)

    def frame():
        wsi.TILES.wait(); wait(150)
        v.gpu.update(); wait(120)
        return arr(v.gpu.grabFramebuffer())

    def inside(a):
        """The middle of the slide on screen (no canvas, no toolbars)."""
        r = v.mapFromScene(QRectF(0, 0, sl.width, sl.height)).boundingRect().intersected(v.viewport().rect())
        k = a.shape[1] / v.viewport().width()
        cx, cy = r.center().x() * k, r.center().y() * k
        hw, hh = r.width() * k * 0.3, r.height() * k * 0.3
        return a[int(cy - hh):int(cy + hh), int(cx - hw):int(cx + hw)]

    f0 = frame()
    key0 = wsi.TILES.key(sl, sl.level_count - 1, 0, 0, False)
    tile0 = wsi.TILES.get(key0)
    tile_bytes = bytes(tile0.constBits()) if tile0 is not None else None
    lv = Levels((30,) * 3, (0.6,) * 3, (220,) * 3)
    win.set_levels(lv)
    f1 = frame()
    d = np.abs(inside(f1) - through(inside(f0), lv))
    # every pixel within the curve's output for its input +-1 level (texture sampling can shift a value by a
    # fraction of a level, which the curve magnifies where it is steep: just above black), plus 3 for rounding
    a0, a1 = inside(f0), inside(f1)
    lo_ = through(np.clip(a0 - 1, 0, 255), lv) - 3
    hi_ = through(np.clip(a0 + 1, 0, 255), lv) + 3
    band = (a1 >= lo_) & (a1 <= hi_)
    check("GPU picture = stored picture through the levels (each pixel within its input +-1 level, mean under 0.3)",
          band.all() and d.mean() < 0.3 and np.abs(inside(f1) - inside(f0)).max() > 20,
          (int(d.max()), float(d.mean())))
    check("button amber while levels show", win.levels_button.icon().cacheKey() == win._levels_icons[1].cacheKey())
    t1 = wsi.TILES.get(key0)
    check("tiles in memory unchanged", tile_bytes is None or (t1 is not None and bytes(t1.constBits()) == tile_bytes))
    mm = v._overview_pixmap().toImage()
    check("overview follows the levels", v._mm_cache[3] == lv.key() and not mm.isNull())

    lv2 = Levels((0, 0, 0), (1, 1, 1), (255, 255, 255)); lv2.set([0], black=60, gamma=2.0)
    win.set_levels(lv2)
    f2 = frame()
    a, b = inside(f2), inside(f0)
    check("one channel alone: red changed, green and blue as stored",
          np.abs(a[..., 1:] - b[..., 1:]).max() <= 1 and np.abs(a[..., 0] - through(b, lv2)[..., 0]).max() <= 3
          and np.abs(a[..., 0] - b[..., 0]).max() > 20,
          (int(np.abs(a[..., 1:] - b[..., 1:]).max()), int(np.abs(a[..., 0] - through(b, lv2)[..., 0]).max())))

    # ---- the panel
    win.levels_button.setChecked(True); wait(200)
    w = win.display_window
    cv = w.view
    check("button opens the panel over the viewer, with the slide's histogram", w is not None and w.isVisible()
          and w.parentWidget() is v and cv.hist is not None and cv.hist.shape == (3, 256))
    allpx = display.histogram(sl.thumb_image, tissue_only=False)
    bright = lambda h: h[:, 230:].sum() / max(1, h.sum())
    check("histogram of the tissue only (the glass left out)", bright(cv.hist) < 0.5 * bright(allpx),
          (round(bright(cv.hist), 3), round(bright(allpx), 3)))
    check("picked channels differ: the field says Mixed, the others show the value",
          w.black.mixed and w.black.text() == "Mixed" and w.gamma.mixed and not w.white.mixed and w.white.value() == 255,
          (w.black.text(), w.gamma.text(), w.white.text()))

    def at(kind):
        return QPoint(round(cv.handles()[kind]), round(cv.track_y()))

    def drag(kind, to_value):
        p0 = at(kind)
        p1 = QPoint(round(cv.x_of(to_value)), p0.y())
        QTest.mousePress(cv, Qt.LeftButton, Qt.NoModifier, p0)
        QTest.mouseMove(cv, QPoint((p0.x() + p1.x()) // 2, p0.y()))
        QTest.mouseMove(cv, p1)
        QTest.mouseRelease(cv, Qt.LeftButton, Qt.NoModifier, p1)
        wait(30)

    drag("black", 80)
    check("dragging black moves the picked channels together (R 60 -> 80, G and B 0 -> 20)",
          win.levels.black == [80, 20, 20], win.levels.black)
    w.black.stepBy(1)
    check("an arrow on a Mixed field moves each channel one step", win.levels.black == [81, 21, 21] and w.black.text() == "Mixed",
          (win.levels.black, w.black.text()))
    w.black.lineEdit().setText("10"); w.black.interpretText()
    check("typing in a Mixed field sets them all", win.levels.black == [10, 10, 10] and not w.black.mixed, win.levels.black)
    drag("white", 200)
    check("dragging white", win.levels.white == [200, 200, 200], win.levels.white)
    QTest.mouseClick(cv, Qt.LeftButton, Qt.NoModifier, QPoint(round(cv.x_of(235)), round(cv.track_y())))
    wait(30)
    check("a click on the track brings the nearest handle there", win.levels.white == [235, 235, 235], win.levels.white)
    QTest.mouseDClick(cv, Qt.LeftButton, Qt.NoModifier, at("white"))
    wait(30)
    check("double-clicking a handle puts it back (white 255)", win.levels.white == [255, 255, 255], win.levels.white)

    for c, chip in enumerate(w.chips):
        chip.setChecked(c in (1, 2))
    check("channel buttons: any combination (G + B)", w.selected() == [1, 2], w.selected())
    w.white.setValue(180)
    check("a field changes the picked channels only", win.levels.white == [255, 180, 180], win.levels.white)
    for chip in w.chips:
        chip.setChecked(False)
    check("never no channel picked", len(w.selected()) == 1 and sum(c.isChecked() for c in w.chips) == 1)
    w.chips[0].setChecked(True); w.chips[1].setChecked(False); w.chips[2].setChecked(False)
    w.gamma.setValue(0.45)
    check("gamma field (red only)", win.levels.gamma[0] == 0.45 and win.levels.gamma[2] == 1.0, win.levels.gamma)
    w.reset()
    check("Reset: only the picked channel (red) back to as stored", (win.levels.black[0], win.levels.gamma[0], win.levels.white[0])
          == (0, 1.0, 255) and win.levels.black[1:] == [10, 10] and win.levels.white[1:] == [180, 180], win.levels.to_dict())
    for chip in w.chips:
        chip.setChecked(True)
    w.reset_all()
    check("Reset all channels", win.levels.is_identity())
    win.set_levels(Levels((10,) * 3, (0.8,) * 3, (240,) * 3)); w.set_levels(win.levels)

    folder = display.settings_folder(os.environ["DIVA_DATA"])
    folder.mkdir(parents=True, exist_ok=True)
    display.save_file(Levels((5,) * 3), folder / "older.json"); wait(1100)
    display.save_file(Levels((7,) * 3), folder / "newer.json")
    names = [f.stem for f in w.saved_files()]
    check("saved settings listed by name, newest first", names[:2] == ["newer", "older"], names)

    # ---- ICC exclusive
    if has_icc:
        win.icc_button.setChecked(True); wait(200)
        check("ICC on: levels paused, kept, histogram grayed, note shown",
              v.tile_item.levels is None and not win.levels.is_identity() and not w.view.enabled_hist and "ICC" in w.note.text())
        check("paused levels: the button shows an amber dot", win.levels_button.icon().cacheKey() == win._levels_icons[2].cacheKey())
        w.gamma.setValue(0.9); wait(100)
        check("a levels change turns ICC off and shows the levels", not win.icc_button.isChecked() and v.tile_item.levels is not None
              and w.view.enabled_hist and not w.note.text())
    else:
        check("ICC exclusivity (needs a slide with a profile)", False, "CMU-1 has no profile here")

    # ---- pointer and size
    from PySide6.QtWidgets import QWidget as _QW
    shapes = {c.cursor().shape() for c in [w] + w.findChildren(_QW) if c is not w.grip}
    check("the plain arrow everywhere on the panel (no hands); the resize arrow only on its corner grip",
          shapes <= {Qt.ArrowCursor, Qt.IBeamCursor} and w.grip.cursor().shape() == Qt.SizeFDiagCursor, shapes)
    w.place_at(QPoint(300, 160))
    s0, h0 = w.size(), w.view.height()
    g = w.grip.rect().center()
    QTest.mousePress(w.grip, Qt.LeftButton, Qt.NoModifier, g)
    QTest.mouseMove(w.grip, g + QPoint(120, 90))
    QTest.mouseRelease(w.grip, Qt.LeftButton, Qt.NoModifier, g + QPoint(120, 90)); wait(50)
    check("dragging the corner grip resizes the panel; the histogram takes the extra room",
          w.width() >= s0.width() + 110 and w.height() >= s0.height() + 80 and w.view.height() >= h0 + 80
          and w.grip.geometry().bottomRight() == w.rect().bottomRight(), (s0, w.size(), h0, w.view.height()))
    check("... and its size is remembered", dialogs.settings().value("display/panel_size") == f"{w.width()},{w.height()}",
          dialogs.settings().value("display/panel_size"))
    big = w.size()
    QTest.mousePress(w.grip, Qt.LeftButton, Qt.NoModifier, g)
    QTest.mouseMove(w.grip, g - QPoint(900, 900))
    QTest.mouseRelease(w.grip, Qt.LeftButton, Qt.NoModifier, g - QPoint(900, 900)); wait(50)
    lo = w.minimumSizeHint()
    check("... never smaller than its contents need", w.width() >= lo.width() and w.height() >= lo.height()
          and w.width() < big.width(), (w.size(), lo))
    w.resize_to(big); w.resized.emit(w.size())
    if has_icc:
        win.icc_button.setChecked(True); wait(150)
        on_h = w.height()
        w.gamma.setValue(0.85); wait(150)               # (turns ICC off: the note goes)
        check("the ICC note comes and goes without undoing the user's size",
              w.width() == big.width() and on_h > big.height() and w.height() == big.height(), (big, on_h, w.size()))

    # ---- remembered
    stored = json.loads(dialogs.settings().value(KEY))
    check("levels remembered", Levels.from_dict(stored) == win.levels)
    w.place_at(QPoint(300, 160)); w.moved.emit(w.pos())
    check("panel place and open state remembered", dialogs.settings().value("display/panel_pos") == "300,160"
          and str(dialogs.settings().value("display/panel_open")).lower() == "true")
    win.icc_button.setChecked(True); wait(100)
    w.hide(); w.deleteLater(); win.display_window = None
    win.levels_button.blockSignals(True); win.levels_button.setChecked(False); win.levels_button.blockSignals(False)
    win._init_levels(); wait(200)
    w = win.display_window
    check("next session: same levels, ICC starts off, the panel open where it was left",
          win.levels == Levels.from_dict(stored) and not win.icc_button.isChecked() and v.tile_item.levels is not None
          and w is not None and w.isVisible() and (w.x(), w.y()) == (300, 160), (w and (w.x(), w.y())))
    check("... at the size it was left", w is not None and w.size() == big, (w and w.size(), big))

    # ---- CPU path
    win.set_levels(lv)
    v.gpu.failed.emit("simulated failure"); wait(300)
    win.set_levels(Levels()); wsi.TILES.wait(); wait(300); v.viewport().repaint(); wait(50)
    c0 = arr(v.screenshot())
    win.set_levels(lv); wait(50); v.viewport().repaint(); wait(50)
    c1 = arr(v.screenshot())
    d = np.abs(inside(c1) - through(inside(c0), lv))
    check("CPU path: same picture through the levels", v.gpu is None and d.max() <= 1 and np.abs(inside(c1) - inside(c0)).max() > 20,
          (int(d.max()), v.gpu is None))

    # ---- reset
    w.set_levels(win.levels)
    w.reset_all(); wait(100)
    check("Reset: slide as stored, button back to normal", win.levels.is_identity() and v.tile_item.levels is None
          and win.levels_button.icon().cacheKey() == win._levels_icons[0].cacheKey())
    w.close_panel(); wait(100)
    check("closing the panel unchecks the button and is remembered", not win.levels_button.isChecked()
          and str(dialogs.settings().value("display/panel_open")).lower() == "false")
    win.close()
except Exception:
    errors.append(traceback.format_exc())
finally:
    st = dialogs.settings()
    for k, val in saved_settings.items():
        if val is None:
            st.remove(k)
        else:
            st.setValue(k, val)

check("no errors", not errors, errors[:1])
for name, ok, info in res:
    print(("PASS " if ok else "FAIL ") + name + (f"  [{info}]" if info and not ok else ""))
print(f"{sum(o for _, o, _ in res)}/{len(res)} passed")
