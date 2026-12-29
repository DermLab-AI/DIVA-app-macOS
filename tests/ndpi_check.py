"""Direct NDPI reader (slides._DirectNdpi): the same pixels as OpenSlide on every level it reads (stored
levels, and OpenSlide's in-between levels decoded at half size), edges and corners included, on tissue
and blank glass; many threads at once = one at a time; color-corrected tiles; faster on one thread
(about 3x, file in memory) and no slower on six.

    .venv\\Scripts\\python tests\\ndpi_check.py <project root> <output folder>
"""
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
sys.path.insert(0, str(ROOT))
import os as _os  # noqa: E402
import tempfile as _tempfile  # noqa: E402
if not _os.environ.get("DIVA_DATA"):               # never the person's own data (Documents/DIVA)
    _os.environ["DIVA_DATA"] = _tempfile.mkdtemp(prefix="diva_ndpi_")

import numpy as np  # noqa: E402

from workbench import slides as wsi  # noqa: E402

FAILS = 0


def check(ok, what, detail=""):
    global FAILS
    print(f"{'PASS' if ok else 'FAIL'} {what} {detail}".rstrip(), flush=True)
    FAILS += not ok


def px(t):
    w, h, data = t
    return np.frombuffer(data, np.uint8).reshape(h, w, 4)[..., :3].astype(np.int16)


def old(s, level, col, row, icc=False):
    d = s._direct
    s._direct = None
    try:
        return s.read_tile_bgrx(level, col, row, icc)
    finally:
        s._direct = d


rng = random.Random(11)
for name in ("CMU-1.ndpi", "Hamamatsu-2.ndpi"):
    path = wsi.SAMPLE_DIR / "other-formats" / name
    if not path.exists():
        print(f"skip {name}: not in data/sample-slides")
        continue
    s = wsi.RealSlide(path)
    s.open()
    d = s._direct
    check(type(d).__name__ == "_DirectNdpi", f"{name}: read directly", type(d).__name__)
    if d is None:
        continue
    used = [lv for lv in range(s.level_count) if d.can(lv)]
    check(len(used) >= 5 and all(d.can(lv) for lv in range(min(5, s.level_count))),
          f"{name}: direct on the detailed levels", f"{used} of {s.level_count}")
    halves = [lv for lv in used if d.layouts[lv]["scale"] == 2]
    stored = {(int(p.imagewidth), int(p.imagelength)) for p in d._tf.pages}
    check(all(s.level_dims[lv] not in stored for lv in halves),
          f"{name}: half-size decoding only where the file doesn't store that size", f"half: {halves}")

    # pixels: on tissue (around the middle of the scanned area) and at the edges and corners, every level
    worst, n = 0, 0
    x, y, w, h = s.content_rect()
    for lv in used:
        lw, lh = s.level_dims[lv]
        cols, rows = (lw - 1) // wsi.TILE + 1, (lh - 1) // wsi.TILE + 1
        ds = s.downsamples[lv]
        cx, cy = int((x + w / 2) / ds) // wsi.TILE, int((y + h / 2) / ds) // wsi.TILE
        cells = {(cols - 1, rows - 1), (cols - 1, 0), (0, rows - 1), (0, 0)}
        for _ in range(4):
            cells.add((min(cols - 1, max(0, cx + rng.randint(-2, 2))), min(rows - 1, max(0, cy + rng.randint(-2, 2)))))
        for c, r in sorted(cells):
            a, b = s.read_tile_bgrx(lv, c, r), old(s, lv, c, r)
            n += 1
            if a[:2] != b[:2]:
                worst = 999
                continue
            worst = max(worst, int(np.abs(px(a) - px(b)).max()))
    check(worst == 0, f"{name}: the same pixels as OpenSlide on every level ({n} tiles, edges included)",
          f"largest difference {worst}")

    # many threads at once
    lv = used[0]
    lw, lh = s.level_dims[lv]
    cx, cy = int(x + w / 2) // wsi.TILE, int(y + h / 2) // wsi.TILE
    grid = [(cx + i, cy + j) for i in range(-4, 4) for j in range(-2, 2)]
    serial = [s.read_tile_bgrx(lv, c, r) for c, r in grid]
    d._blocks.clear()
    d._block_bytes = 0
    with ThreadPoolExecutor(6) as ex:
        par = list(ex.map(lambda t: s.read_tile_bgrx(lv, *t), grid))
    check([(t[0], t[1], bytes(t[2])) for t in par] == [(t[0], t[1], bytes(t[2])) for t in serial], f"{name}: {len(grid)} tiles read by 6 threads match one-at-a-time reads")

    # color profile, if any
    if s.has_icc():
        a, b = s.read_tile_bgrx(lv, cx, cy, icc=True), old(s, lv, cx, cy, icc=True)
        check(int(np.abs(px(a) - px(b)).max()) <= 1, f"{name}: color-corrected tiles match")

    # speed on tissue, the file already in memory, both readers starting with empty caches
    import openslide
    th = np.asarray(s._osr.get_thumbnail((400, 400)).convert("L"), np.float32)
    k = th.shape[1] / lw
    b = max(2, int(4 * wsi.TILE * k))
    best = min(((th[j:j + b, i:i + b].mean(), i, j) for j in range(0, th.shape[0] - b, max(1, b // 2))
                for i in range(0, th.shape[1] - b, max(1, b // 2))))
    tx, ty = int(best[1] / k) // wsi.TILE, int(best[2] / k) // wsi.TILE
    cells = [(tx + i, ty + j) for i in range(4) for j in range(4)]
    for c, r in cells:                           # read once: the file's bytes are now in memory
        old(s, lv, c, r)
    s._osr.set_cache(openslide.OpenSlideCache(1))
    t0 = time.perf_counter()
    for c, r in cells:
        old(s, lv, c, r)
    t_old = (time.perf_counter() - t0) * 1000 / len(cells)
    s._osr.set_cache(wsi._openslide_cache())
    d._blocks.clear()
    d._block_bytes = 0
    t0 = time.perf_counter()
    for c, r in cells:
        s.read_tile_bgrx(lv, c, r)
    t_new = (time.perf_counter() - t0) * 1000 / len(cells)
    check(t_new * 2.5 < t_old, f"{name}: faster on tissue, one thread (4 x 4 tiles, darkest area of the thumbnail)",
          f"{t_new:.1f} ms vs {t_old:.1f} ms per tile (OpenSlide)")
    # as DIVA reads: 6 threads, a 7 x 5 patch of tissue tiles (each reader with empty caches, file in memory)
    patch = [(tx - 1 + i, ty - 1 + j) for i in range(7) for j in range(5)]
    for c, r in patch:
        old(s, lv, c, r)
    s._osr.set_cache(openslide.OpenSlideCache(1))
    t0 = time.perf_counter()
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(lambda cr: old(s, lv, *cr), patch))
    p_old = time.perf_counter() - t0
    s._osr.set_cache(wsi._openslide_cache())
    d._blocks.clear()
    d._block_bytes = 0
    t0 = time.perf_counter()
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(lambda cr: s.read_tile_bgrx(lv, *cr), patch))
    p_new = time.perf_counter() - t0
    # with the file in memory and 6 threads OpenSlide keeps up (its strips decode in parallel too): the
    # direct reader must not be slower (with some room for timing noise on a busy laptop)
    check(p_new < p_old * 1.3, f"{name}: no slower with 6 threads ({len(patch)} tiles)",
          f"{p_new * 1000:.0f} ms vs {p_old * 1000:.0f} ms (OpenSlide)")

print("DONE", "all passed" if not FAILS else f"{FAILS} failed")
sys.exit(1 if FAILS else 0)
