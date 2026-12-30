"""OME-TIFF direct reader: same colors as the stored pixels at every level (edges too), and faster than zarr.
argv: project root."""
import os, sys, time, random
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, sys.argv[1])
from _start import ome_sample
import os as _os  # noqa: E402
import tempfile as _tempfile  # noqa: E402
if not _os.environ.get("DIVA_DATA"):               # never the person's own data (Documents/DIVA)
    _os.environ["DIVA_DATA"] = _tempfile.mkdtemp(prefix="diva_ome_")
os.environ["QT_QPA_PLATFORM"] = "offscreen"
from PySide6.QtWidgets import QApplication
app = QApplication([])
from PIL import Image
from workbench import slides as wsi

root = os.path.join(sys.argv[1], "data", "sample-slides", "ome-tiff")
res = []


def old_tile(sl, level, col, row):
    """Reference: the stored pixels at exactly this tile's position, read through zarr (the previous
    path also went through PIL and could start a pixel early on levels whose downsample isn't whole)."""
    import numpy as np
    osr = sl.open()
    lw, lh = sl.level_dims[level]
    x, y = col * wsi.TILE, row * wsi.TILE
    w, h = min(wsi.TILE, lw - x), min(wsi.TILE, lh - y)
    sl_ = {"Y": slice(y, y + h), "X": slice(x, x + w)}
    arr = np.squeeze(osr.arrays[level][tuple(sl_.get(ax, slice(None)) for ax in osr.axes)])
    if arr.ndim == 3 and [ax for ax in osr.axes if ax in "SYX"].index("S") == 0:
        arr = np.moveaxis(arr, 0, -1)
    out = np.zeros((h, w, 4), np.uint8)
    out[..., 0], out[..., 1], out[..., 2] = arr[..., 2], arr[..., 1], arr[..., 0]
    return w, h, out.tobytes()


for name in (ome_sample(1), ome_sample(2)):
    sl = wsi.RealSlide(os.path.join(root, name))
    osr = sl.open()
    t0 = time.perf_counter()
    osr.prewarm()
    prewarm = time.perf_counter() - t0
    direct_levels = [d is not None for d in osr._tiles.layouts]
    rng = random.Random(1)
    same = total = 0
    bad = []
    for level in range(sl.level_count):
        lw, lh = sl.level_dims[level]
        cols, rows = -(-lw // wsi.TILE), -(-lh // wsi.TILE)
        picks = {(0, 0), (cols - 1, rows - 1), (cols - 1, 0), (0, rows - 1)}
        picks |= {(rng.randrange(cols), rng.randrange(rows)) for _ in range(6)}
        for col, row in picks:
            a = sl.read_tile_bgrx(level, col, row)
            b = old_tile(sl, level, col, row)
            total += 1
            import numpy as np
            if a[:2] == b[:2] and np.array_equal(np.frombuffer(a[2], np.uint8).reshape(-1, 4)[:, :3],
                                                 np.frombuffer(b[2], np.uint8).reshape(-1, 4)[:, :3]):
                same += 1
            else:
                bad.append((level, col, row, a[:2], b[:2]))
    res.append((f"{name}: new tiles' colors identical to the stored pixels ({same}/{total}, edges included)", same == total, bad[:3]))
    res.append((f"{name}: tiled levels read directly {direct_levels}", any(direct_levels)))
    # timing at the full-resolution level, warmed
    lw, lh = sl.level_dims[0]
    tiles = [(c, r) for r in range(20, 32) for c in range(15, 27)]
    for c, r in tiles[:40]:
        sl.read_tile_bgrx(0, c, r); old_tile(sl, 0, c, r)
    for c, r in tiles:
        sl.read_tile_bgrx(0, c, r)
    times = {}
    for label, fn in (("new", lambda t: sl.read_tile_bgrx(0, *t)), ("old", lambda t: old_tile(sl, 0, *t))):
        t0 = time.perf_counter()
        for t in tiles:
            fn(t)
        t1 = time.perf_counter()
        with ThreadPoolExecutor(6) as ex:
            list(ex.map(fn, tiles))
        t2 = time.perf_counter()
        times[label] = (1000 * (t1 - t0) / len(tiles), 1000 * (t2 - t1) / len(tiles))
    print(f"{name}: per tile, 1 thread new {times['new'][0]:.1f} ms vs old {times['old'][0]:.1f} ms; "
          f"6 threads new {times['new'][1]:.1f} ms vs old {times['old'][1]:.1f} ms; strip levels decoded in {prewarm:.2f} s")
    res.append((f"{name}: faster with 6 threads", times["new"][1] < times["old"][1]))

for r in res:
    print(("PASS " if r[1] else "FAIL ") + r[0] + (f"  [{r[2]}]" if len(r) > 2 and not r[1] else ""))
