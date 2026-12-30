"""Half-size levels for JPEG 2000 slides (RealSlide._add_half_levels): where they are added, which level
the viewer picks, pixels against the full-size level shrunk 2x (no shift, no color change, edges),
the fallback when half-size decoding fails, ICC, many threads at once, and the time to fill a view.

    .venv\\Scripts\\python tests\\half_check.py <project root> <output folder>
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
sys.path.insert(0, str(ROOT))
from _start import ome_sample
import os as _os  # noqa: E402
import tempfile as _tempfile  # noqa: E402
if not _os.environ.get("DIVA_DATA"):               # never the person's own data (Documents/DIVA)
    _os.environ["DIVA_DATA"] = _tempfile.mkdtemp(prefix="diva_half_")

import numpy as np

from workbench import slides as wsi

FAILS = 0


def check(ok, what, detail=""):
    global FAILS
    print(f"{'PASS' if ok else 'FAIL'} {what} {detail}".rstrip(), flush=True)
    FAILS += not ok


def px(tile):
    w, h, data = tile
    return np.frombuffer(data, np.uint8).reshape(h, w, 4)[..., :3].astype(np.float64)


def box_ref(s, half, col, row):
    """The same tile made the plain way: the full-size level's 2x region, averaged 2 x 2."""
    stored = s.level_src[half][0]
    full = next(i for i, (k, f) in enumerate(s.level_src) if k == stored and f == 1)
    w, h = s.read_tile_bgrx(half, col, row)[:2]
    a = np.zeros((2 * h, 2 * w, 3))
    lw, lh = s.level_dims[full]
    for j in range(2):
        for i in range(2):
            c, r = 2 * col + i, 2 * row + j
            if c * wsi.TILE >= lw or r * wsi.TILE >= lh:
                continue
            t = px(s.read_tile_bgrx(full, c, r))
            a[j * wsi.TILE:j * wsi.TILE + t.shape[0], i * wsi.TILE:i * wsi.TILE + t.shape[1]] = t
    # at an odd edge the last pixel stands in for its missing neighbor
    fw, fh = min(2 * w, lw - 2 * col * wsi.TILE), min(2 * h, lh - 2 * row * wsi.TILE)
    a = a[:fh, :fw]
    a = np.pad(a, ((0, 2 * h - fh), (0, 2 * w - fw), (0, 0)), mode="edge")
    return a.reshape(h, 2, w, 2, 3).mean((1, 3))


def psnr(a, b):
    m = ((a - b) ** 2).mean()
    return 99.0 if m == 0 else 10 * np.log10(255 ** 2 / m)


by = {s.name: s for g, _ in wsi.SAMPLE_GROUPS for s in wsi.scan_folder(wsi.SAMPLE_DIR / g)}

# ---- where half-size levels are added
for name in ("CMU-1.svs", "CMU-3.svs", "Leica-4", "3DHISTECH-1", ome_sample(1)):
    s = by.get(name)
    if s is not None:
        s.open()
        check(all(f == 1 for _, f in s.level_src), f"{name} (not JPEG 2000): no extra levels",
              str(s.level_src))

for name in ("JP2K-33003-1.svs", "JP2K-33003-1-v2"):
    s = by.get(name)
    if s is None:
        print(f"skip {name}: not in data/sample-slides")
        continue
    s.open()
    halves = [i for i, (_, f) in enumerate(s.level_src) if f == 2]
    check(len(halves) == 1 and abs(s.downsamples[halves[0]] - 2 * s.downsamples[halves[0] - 1]) < 1e-9,
          f"{name}: one half-size level, between the 4x jump", f"{[round(d, 2) for d in s.downsamples]}")
    if not halves:
        continue
    hl = halves[0]
    check(s.level_for(1.99) == hl - 1 and s.level_for(2.0) == hl and s.level_for(3.9) == hl
          and s.level_for(4.01) == hl + 1, f"{name}: the viewer reads it from 2x to just under 4x")

    # ---- pixels: tissue tiles, the last column, the last row and the corner
    lw, lh = s.level_dims[hl]
    cols, rows = (lw - 1) // wsi.TILE + 1, (lh - 1) // wsi.TILE + 1
    x, y, w, h = s.content_rect()
    ds = s.downsamples[hl]
    cx, cy = int((x + w / 2) / ds) // wsi.TILE, int((y + h / 2) / ds) // wsi.TILE
    cells = sorted({(cx, cy), (cx + 1, cy), (cx, cy + 1), (cols - 1, cy), (cx, rows - 1), (cols - 1, rows - 1)})
    worst_psnr, shift_ok, colour, sizes = 99.0, True, 0.0, True
    for col, row in cells:
        got_t = s.read_tile_bgrx(hl, col, row)
        want_w, want_h = min(wsi.TILE, lw - col * wsi.TILE), min(wsi.TILE, lh - row * wsi.TILE)
        sizes &= got_t[:2] == (want_w, want_h)
        got, ref = px(got_t), box_ref(s, hl, col, row)
        inner = (slice(3, -3), slice(3, -3))
        worst_psnr = min(worst_psnr, psnr(got[inner], ref[inner]))
        colour = max(colour, float(np.abs(got.reshape(-1, 3).mean(0) - ref.reshape(-1, 3).mean(0)).max()))
        # no offset: the best match against the plain shrink is with no shift
        best = min(((np.abs(got[3 + dy:-3 + dy, 3 + dx:-3 + dx] - ref[3:-3, 3:-3]).mean(), (dx, dy))
                    for dy in (-1, 0, 1) for dx in (-1, 0, 1)))
        shift_ok &= best[1] == (0, 0)
    check(sizes, f"{name}: half-size tiles have the level's sizes, edges included ({len(cells)} tiles)")
    check(worst_psnr >= 23, f"{name}: half-size pixels match the full level shrunk 2x",
          f"worst {worst_psnr:.1f} dB (JPEG 2000's own sharper shrink vs plain averaging)")
    check(shift_ok, f"{name}: no offset against the full-size level")
    check(colour < 1.5, f"{name}: no color change", f"largest mean channel difference {colour:.2f}")

    # ---- fallback: if half-size decoding fails, the full level shrunk 2x (exactly the plain way)
    real = s._direct.read_half
    s._direct.read_half = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("simulated"))
    try:
        fb = px(s.read_tile_bgrx(hl, cx, cy))
    finally:
        s._direct.read_half = real
    ref = box_ref(s, hl, cx, cy)
    check(np.abs(fb - ref).max() <= 1, f"{name}: when half-size decoding fails, the full level is shrunk instead")

    # ---- ICC on half-size tiles
    if s.has_icc():
        a, b = s.read_tile_bgrx(hl, cx, cy, icc=True), s.read_tile_bgrx(hl, cx, cy, icc=False)
        check(a[:2] == b[:2] and bytes(a[2]) != bytes(b[2]), f"{name}: color-corrected half-size tiles")

    # ---- many threads at once
    grid = [(cx + i, cy + j) for i in range(-2, 3) for j in range(-2, 2)
            if 0 <= cx + i < cols and 0 <= cy + j < rows]
    serial = [s.read_tile_bgrx(hl, c, r) for c, r in grid]
    with ThreadPoolExecutor(6) as ex:
        par = list(ex.map(lambda t: s.read_tile_bgrx(hl, *t), grid))
    check([(t[0], t[1], bytes(t[2])) for t in par] == [(t[0], t[1], bytes(t[2])) for t in serial], f"{name}: {len(grid)} half-size tiles read by 6 threads match one-at-a-time reads")

    # ---- time to fill a 1900 x 1250 view at 3.9x (the worst zoom before), with and without the level
    def fill(level):
        ds_l = s.downsamples[level]
        span = 3.9 / ds_l                       # level pixels per screen pixel
        n_c, n_r = int(1900 * span / wsi.TILE) + 1, int(1250 * span / wsi.TILE) + 1
        lw_l, lh_l = s.level_dims[level]
        c0 = max(0, int((x + w / 2) / ds_l) // wsi.TILE - n_c // 2)
        r0 = max(0, int((y + h / 2) / ds_l) // wsi.TILE - n_r // 2)
        todo = [(c, r) for c in range(c0, c0 + n_c) for r in range(r0, r0 + n_r)
                if c * wsi.TILE < lw_l and r * wsi.TILE < lh_l]
        t0 = time.perf_counter()
        with ThreadPoolExecutor(6) as ex:
            list(ex.map(lambda t: s.read_tile_bgrx(level, *t), todo))
        return time.perf_counter() - t0, len(todo)
    fill(hl - 1); fill(hl)                      # file now in memory: compare decoding, not the disk
    t_old, n_old = fill(hl - 1)
    t_new, n_new = fill(hl)
    check(t_new < t_old * 0.6, f"{name}: view at 3.9x fills faster",
          f"{t_new:.2f} s ({n_new} tiles) vs {t_old:.2f} s ({n_old} tiles) from full size")

print("DONE", "all passed" if not FAILS else f"{FAILS} failed")
sys.exit(1 if FAILS else 0)
