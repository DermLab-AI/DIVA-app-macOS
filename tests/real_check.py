"""Opens every real slide in DIVA: fit, zoom to full resolution on tissue, pan. Saves grabs for review."""
import statistics
import sys

import numpy as np
import time
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import os as _os  # noqa: E402
import tempfile as _tempfile  # noqa: E402
if not _os.environ.get("DIVA_DATA"):               # never the person's own data (Documents/DIVA)
    _os.environ["DIVA_DATA"] = _tempfile.mkdtemp(prefix="diva_real_")
out = Path(sys.argv[2])
out.mkdir(exist_ok=True)
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QImage, QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from workbench import slides as wsi, theme
from workbench.app import MainWindow
from workbench.viewer import DATABASE, folder_slides

def evwait(ms):
    """Wait like the app does: run the event loop (it releases Python's GIL, unlike QTest.qWait)."""
    from PySide6.QtCore import QEventLoop, QTimer
    loop = QEventLoop(); QTimer.singleShot(max(0, int(ms)), loop.quit); loop.exec()


app = QApplication([]); theme.apply(app)
win = MainWindow(); win.resize(1600, 960); win.show(); QTest.qWaitForWindowExposed(win); evwait(300)
v = win.viewer; v.animate = False
res = []
node = next((n for n in DATABASE if n["name"].startswith("Sample slides")), None)
groups = {c["name"]: c["slides"] for c in node["children"]} if node else {}
res.append(("sample folder has SVS, DICOM WSI and OME-TIFF first", list(groups)[:3] == ["SVS", "DICOM WSI", "OME-TIFF"], list(groups)))
res.append(("4 SVS, 4 DICOM, 2 OME-TIFF", [len(groups.get(k, [])) for k in ("SVS", "DICOM WSI", "OME-TIFF")] == [4, 4, 2],
            [len(groups.get(k, [])) for k in ("SVS", "DICOM WSI", "OME-TIFF")]))
only = sys.argv[3].split(",") if len(sys.argv) > 3 else None
reals = [s for g, ss in groups.items() if not only or g in only for s in ss]


def settle():
    for _ in range(40):
        evwait(30)
        wsi.TILES.wait()
        QApplication.processEvents()
        if not wsi.TILES.pending:
            break
    evwait(60)


def detail(img):
    """Std-dev of gray levels on a coarse grid: ~0 for a blank or one-color view."""
    g = img.convertToFormat(QImage.Format_Grayscale8)
    w, h = g.width(), g.height()
    vals = [g.pixelColor(int(w * (i + 0.5) / 40), int(h * (j + 0.5) / 30)).red() for i in range(40) for j in range(30)]
    return statistics.pstdev(vals)


def tissue_point(s):
    """Slide coordinates of the darkest (most stained) spot in the thumbnail."""
    t = s.thumb_image.scaled(96, 96, Qt.KeepAspectRatio, Qt.SmoothTransformation).convertToFormat(QImage.Format_Grayscale8)
    best = min(((t.pixelColor(x, y).red(), x, y) for x in range(2, t.width() - 2) for y in range(2, t.height() - 2)))
    _, x, y = best
    return QPointF((x + 0.5) / t.width() * s.width, (y + 0.5) / t.height() * s.height)


wsi.THUMBS.wait()
rows = []
for s in reals:
    t0 = time.perf_counter()
    win.open_slide(s)
    t_open = time.perf_counter() - t0
    ok_open = v.slide is s and not s.error
    if not ok_open:
        res.append((f"{s.name}: opens", False, s.error or win.st_msg.text()))
        continue
    settle()
    fit_img = v.viewport().grab().toImage()
    d_fit = detail(fit_img)
    fit_img.save(str(out / f"{s.name}_1_fit.png"))
    # full resolution (1 screen px = 1 level-0 px) on tissue
    p = tissue_point(s)
    v._set_view(1.0 / v.devicePixelRatioF(), p)
    t1 = time.perf_counter()
    settle()
    t_tiles = time.perf_counter() - t1
    full = v.viewport().grab().toImage()
    d_full = detail(full)
    level_full = v.tile_item.last_level
    full.save(str(out / f"{s.name}_2_full.png"))
    # pan by dragging 300 px with the pan tool
    c0 = v.mapToScene(v.viewport().rect().center())
    vp = v.viewport(); a = vp.rect().center()
    QTest.mousePress(vp, Qt.LeftButton, Qt.NoModifier, a)
    for k in range(1, 11):
        p = a + QPoint(-30 * k, 0)
        if sys.platform == "darwin":
            # Deliver the drag directly to this view, independent of the desktop pointer.
            QApplication.sendEvent(vp, QMouseEvent(QEvent.MouseMove, QPointF(p), QPointF(vp.mapToGlobal(p)),
                                                   Qt.NoButton, Qt.LeftButton, Qt.NoModifier))
        else:
            QTest.mouseMove(vp, p)
        evwait(5)
    QTest.mouseRelease(vp, Qt.LeftButton, Qt.NoModifier, a + QPoint(-300, 0))
    c1 = v.mapToScene(v.viewport().rect().center())
    moved = (c1.x() - c0.x()) * v.transform().m11()
    settle()
    panned = v.viewport().grab().toImage()
    panned.save(str(out / f"{s.name}_3_panned.png"))
    ov = v._overview_pixmap()
    rows.append((s.name, f"{s.format} via {s.reader}", f"{s.width}x{s.height}", s.level_count, f"{s.mpp:.3f}" if s.mpp else "-",
                 f"{s.base_mag:g}x", f"{t_open:.2f}s", f"{t_tiles:.2f}s", level_full, f"{d_fit:.0f}", f"{d_full:.0f}",
                 "label" if s.label_image is not None else "-"))
    res.append((f"{s.name}: fit view shows the slide", d_fit > 6, f"{d_fit:.1f}"))
    res.append((f"{s.name}: full resolution reads level 0 and shows detail", level_full == 0 and d_full > 6, (level_full, f"{d_full:.1f}")))
    sr = v.sceneRect(); vis = v.mapToScene(v.viewport().rect()).boundingRect()
    at_edge = vis.right() >= sr.right() - 2          # the view stops at the slide's edge (small slides)
    res.append((f"{s.name}: drag pans by the drag distance (or to the edge)", abs(moved - 300) < 3 or (moved > 0 and at_edge), f"{moved:.1f}"))
    res.append((f"{s.name}: overview and status", not ov.isNull() and s.name in win.st_slide.text(), win.st_slide.text()))
    print("closing", s.name, [x.name for x in win.open_slides], win.st_msg.text(), flush=True)
    if s in win.open_slides: win.close_slide(s)

print("name | format and reader | size | levels | mpp | obj | open | tiles@full | level | detail fit | detail full | label")
for r in rows:
    print(" | ".join(map(str, r)))
import tempfile
junk = Path(tempfile.mkdtemp()) / "not-a-slide.svs"            # an unreadable "slide" (the Ventana BIF opens since 0.11)
junk.write_bytes(b"II*\x00" + bytes(range(256)) * 64)
bad = wsi.RealSlide(junk)
win.slides.select_folder(["Sample slides", "DICOM WSI"])
res.append(("DICOM folders list as one slide each", win.slides.list.count() == 4 and win.slides.count.text() == "4", win.slides.list.count()))
before = list(win.open_slides)
win.open_slide(bad)
res.append(("unreadable file: message, no tab, previous view kept", bad not in win.open_slides and "Can't open not-a-slide.svs" in win.st_msg.text()
            and win.open_slides == before, win.st_msg.text()))
bif = wsi.RealSlide(wsi.SAMPLE_DIR / "unsupported" / "Ventana-1.bif")
if bif.path.exists():                                           # OpenSlide 4.0.1 rejects it; lamelle reads it
    win.open_slide(bif)
    evwait(2000)
    t = bif.read_tile_bgrx(bif.level_count - 1, 0, 0)
    res.append(("Ventana DP 200 BIF opens (lamelle): tab, levels, a tile", bif in win.open_slides and bif.level_count > 1
                and t[0] > 0 and (bif.reader or "").startswith("lamelle"), f"{bif.reader} {bif.level_count} levels"))
    if bif in win.open_slides:
        win.close_slide(bif)
res.append(("tile cache stays under its cap", wsi.TILES.bytes <= wsi.TILES.cap, f"{wsi.TILES.bytes / 1e6:.0f} MB of {wsi.TILES.cap / 1e6:.0f} MB"))


def level_shift(rd, level, base, n=256, k=16):
    """How far `level` of reader `rd` sits from its finer `base` level: the median shift (x and y) over k tissue
    spots (seeded), in level-0 px."""
    import cv2
    ds, db = rd.level_downsamples[level], rd.level_downsamples[base]
    g = lambda im: np.asarray(im.convert("L"), np.float32)  # noqa: E731
    rng, out = np.random.default_rng(1), []
    regions = rd.s.data_regions(0)
    for _ in range(60):
        rx, ry, rw, rh = regions[rng.integers(len(regions))]
        x, y = int(rx + rng.uniform(0.15, 0.85) * rw), int(ry + rng.uniform(0.15, 0.85) * rh)
        lv = g(rd.read_region((x, y), level, (n, n)))
        N = int(round(n * ds / db))
        ref = cv2.resize(g(rd.read_region((x, y), base, (N, N))), (n, n), interpolation=cv2.INTER_AREA)
        if lv.std() < 10 or ref.std() < 10:
            continue
        (dx, dy), r = cv2.phaseCorrelate(ref, lv, cv2.createHanningWindow((n, n), cv2.CV_32F))
        if r > 0.3:
            out.append((dx * ds, dy * ds))
        if len(out) >= k:
            break
    return float(np.hypot(*np.median(out, axis=0))) if out else float("nan")   # the bias, not each spot's noise


# lamelle's coarse levels where read_region (VALIS, Align slides) says they are: a level-0 location between two level
# pixels resampled there (lamelle truncates it), Leica's region placed by its own pixels, MRXS 16x and coarser built
# from 8x. Uncorrected (2026-12-20): 7.7 / 12.8 level-0 px (MRXS 16x / 32x), 3.5 (SCN 16x); corrected 0.3 / 2.5 / 0.7.
for name, level, base in (("CMU-1-Saved-1_2.mrxs", 4, 2), ("CMU-1-Saved-1_2.mrxs", 5, 2), ("Leica-1.scn", 2, 0)):
    path = wsi.SAMPLE_DIR / "other-formats" / name
    if not path.exists():
        continue
    rd = wsi._LamelleSlide(path)
    sh, lim = level_shift(rd, level, base), max(2.0, 0.15 * rd.level_downsamples[level])
    res.append((f"{name}: lamelle's level {level} sits on level {base} (read_region)", sh <= lim,
                f"median {sh:.1f} level-0 px (at most {lim:.1f})"))
for n, ok, note in res:
    print("PASS" if ok else "FAIL", n, note)
sys.exit(0 if all(r[1] for r in res) else 1)
