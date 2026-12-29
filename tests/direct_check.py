"""Direct tile readers (SVS through tifffile, DICOM through wsidicom's stored frames): the same pixels as
the reader they replace (OpenSlide, or wsidicom's own decoding), on every level, edge tiles included,
and faster.

    .venv\\Scripts\\python tests\\direct_check.py <project root> <output folder>
"""
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
sys.path.insert(0, str(ROOT))
import os as _os  # noqa: E402
import tempfile as _tempfile  # noqa: E402
if not _os.environ.get("DIVA_DATA"):               # never the person's own data (Documents/DIVA)
    _os.environ["DIVA_DATA"] = _tempfile.mkdtemp(prefix="diva_direct_")

import numpy as np

from workbench import slides as wsi

FAILS = 0


def check(ok, what, detail=""):
    global FAILS
    print(f"{'PASS' if ok else 'FAIL'} {what} {detail}".rstrip(), flush=True)
    FAILS += not ok


def px(tile):
    w, h, data = tile
    return np.frombuffer(data, np.uint8).reshape(h, w, 4)[..., :3].astype(np.int16)


def stored(s, level, col, row):
    """The file's own pixels for a tile, decoded independently: tifffile's zarr view of the TIFF page, or
    for DICOM wsidicom's own region read (in level pixels, its own decoder)."""
    lw, lh = s.level_dims[level]
    x, y = col * wsi.TILE, row * wsi.TILE
    lay = s._direct.layouts[s.level_src[level][0]]
    if "level" in lay:
        lv = lay["level"]
        img = s._direct.w.read_region((x, y), lv.level, (min(lw, x + wsi.TILE) - x, min(lh, y + wsi.TILE) - y))
        return np.asarray(img.convert("RGB"))[..., ::-1].astype(np.int16)
    import zarr
    page = lay["page"]
    z = zarr.open(page.aszarr(), mode="r")
    lw, lh = s.level_dims[level]
    x, y = col * wsi.TILE, row * wsi.TILE
    a = np.asarray(z[y:min(lh, y + wsi.TILE), x:min(lw, x + wsi.TILE)])
    return a[..., 2::-1].astype(np.int16)            # B, G, R like px()


def tiles_to_test(s, level, rng):
    """Edge tiles (last column, last row, corner) and a few on tissue near the middle."""
    lw, lh = s.level_dims[level]
    cols, rows = (lw - 1) // wsi.TILE + 1, (lh - 1) // wsi.TILE + 1
    out = {(cols - 1, rows - 1), (cols - 1, rows // 2), (cols // 2, rows - 1), (0, 0)}
    x, y, w, h = s.content_rect()
    ds = s.downsamples[level]
    cx, cy = int((x + w / 2) / ds) // wsi.TILE, int((y + h / 2) / ds) // wsi.TILE
    for _ in range(4):
        out.add((min(cols - 1, max(0, cx + rng.randint(-3, 3))), min(rows - 1, max(0, cy + rng.randint(-3, 3)))))
    return sorted(out)


def warm_files(s):
    """Read the slide's file(s) once, so the timed reads below don't depend on whether Windows still has them cached."""
    p = Path(s.path)
    for f in ([p] if p.is_file() else sorted(q for q in p.rglob("*") if q.is_file())):
        with open(f, "rb") as fh:
            while fh.read(1 << 24):
                pass


def read_old_and_direct(s, direct, level, col, row, direct_first=True):
    """A tile through the direct reader and through the old one, in the order given: (direct tile, old tile,
    direct seconds, old seconds)."""
    out = {}
    for which in (("direct", "old") if direct_first else ("old", "direct")):
        s._direct = direct if which == "direct" else None
        t0 = time.perf_counter()
        tile = s.read_tile_bgrx(level, col, row)
        out[which] = (tile, time.perf_counter() - t0)
    s._direct = direct
    return out["direct"][0], out["old"][0], out["direct"][1], out["old"][1]


# (slide, how close: largest allowed difference in any channel of any pixel, and on average)
CASES = {"CMU-1-Small-Region.svs": (0, 0.0), "CMU-1.svs": (0, 0.0), "CMU-3.svs": (0, 0.0),
         "JP2K-33003-1.svs": (2, 0.6), "Leica-4": (0, 0.0), "3DHISTECH-1": (0, 0.0),
         "JP2K-33003-1-v2": (2, 0.6)}

by = {s.name: s for g, _ in wsi.SAMPLE_GROUPS for s in wsi.scan_folder(wsi.SAMPLE_DIR / g)}
rng = random.Random(7)
for name, (max_ok, mean_ok) in CASES.items():
    s = by.get(name)
    if s is None:
        print(f"skip {name}: not in data/sample-slides")
        continue
    s.open()
    direct = s._direct
    check(direct is not None, f"{name}: direct reader in use", type(direct).__name__ if direct else "")
    if direct is None:
        continue
    tiles = [(level, col, row) for level in range(s.level_count)
             if s.level_src[level][1] == 1 and direct.can(s.level_src[level][0])   # stored levels (half-size: half_check)
             for col, row in tiles_to_test(s, level, rng)]
    # a fair race (it used to fail in full runs, 5 Dec 2026): the direct reader always went first, so it paid the
    # disk reads (other suites had pushed the file out of Windows' cache) and its one-time setup, and the old
    # reader then read the same bytes from memory. Now: the file read once beforehand, each reader's setup on a
    # tile that isn't timed, the order alternating tile by tile, and the median tile times compared.
    warm_files(s)
    spare = next(((0, c_, r_) for c_, r_ in ((1, 1), (2, 1), (1, 2), (2, 2)) if (0, c_, r_) not in tiles), None)
    if spare is not None:
        read_old_and_direct(s, direct, *spare)
    worst, means, td, to, n = 0, [], [], [], 0
    for i, (level, col, row) in enumerate(tiles):
        a, b, ta, tb = read_old_and_direct(s, direct, level, col, row, direct_first=i % 2 == 0)
        td.append(ta)
        to.append(tb)
        n += 1
        if a[:2] != b[:2]:
            check(False, f"{name} L{level} ({col},{row}) size", f"{a[:2]} vs {b[:2]}")
            continue
        # SVS level 0: the same as OpenSlide. SVS coarser levels: the same as the stored pixels (OpenSlide
        # places them by a downsample like 4.0001, so its tiles there are shifted by a pixel part of the
        # way across; the direct reader takes the stored tiles as they are). DICOM: wsidicom's own reads.
        ref = px(b) if level == 0 and "page" in direct.layouts[0] else stored(s, level, col, row)
        d = np.abs(px(a) - ref)
        worst = max(worst, int(d.max()))
        means.append(float(d.mean()))
    check(worst <= max_ok and max(means) <= mean_ok,
          f"{name}: same pixels as before on every level ({n} tiles, edges included)",
          f"largest difference {worst}, mean {max(means):.3f}")
    md, mo = statistics.median(td), statistics.median(to)
    check(md < mo, f"{name}: faster (median tile)", f"{md * 1000:.1f} ms vs {mo * 1000:.1f} ms per tile")

    # color-corrected tiles: the same profile transform on the same pixels
    if s.has_icc():
        col, row = tiles_to_test(s, 0, random.Random(3))[-1]
        a = s.read_tile_bgrx(0, col, row, icc=True)
        s._direct = None
        b = s.read_tile_bgrx(0, col, row, icc=True)
        s._direct = direct
        ref = px(b) if "page" in direct.layouts[0] else None
        ok = a[:2] == b[:2] and (ref is None or int(np.abs(px(a) - ref).max()) <= max_ok)
        check(ok, f"{name}: color-corrected (ICC) tiles match too")

    # many threads at once (as DIVA reads): the same pixels as one at a time
    level = next(lv for lv in range(s.level_count) if direct.can(lv))
    lw, lh = s.level_dims[level]
    x, y, w, h = s.content_rect()
    cx, cy = int(x + w / 2) // wsi.TILE, int(y + h / 2) // wsi.TILE
    cols, rows = (lw - 1) // wsi.TILE + 1, (lh - 1) // wsi.TILE + 1
    cells = sorted({(min(cols - 1, max(0, cx + i)), min(rows - 1, max(0, cy + j))) for i in range(-3, 3) for j in range(-2, 2)})
    serial = [s.read_tile_bgrx(level, c, r) for c, r in cells]
    if hasattr(direct, "_frames"):
        direct._frames.clear()
        direct._frame_bytes = 0
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(6) as ex:
        par = list(ex.map(lambda t: s.read_tile_bgrx(level, *t), cells))
    check([(t[0], t[1], bytes(t[2])) for t in par] == [(t[0], t[1], bytes(t[2])) for t in serial], f"{name}: {len(cells)} tiles read by 6 threads at once match one-at-a-time reads")

print("DONE", "all passed" if not FAILS else f"{FAILS} failed")
sys.exit(1 if FAILS else 0)
