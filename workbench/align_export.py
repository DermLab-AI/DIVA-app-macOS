"""Aligned images written by DIVA itself: each slide of an alignment moved onto the reference and saved as a pyramid
OME-TIFF (JPEG, quality 90), from the warp VALIS found (kept with the alignment, see align_worker.field), without
VALIS or a temporary copy of the slide.

The output is written tile by tile, top to bottom: for each 1024 px block, where each of its pixels comes from on
the slide (VALIS's displacement field, then its matrix), the slide area that covers is read (DIVA's readers), moved
into place (bicubic), and cut into 512 px tiles. Blocks run on several threads; the smaller pyramid levels are made
from the rows as they pass and kept compressed until level 0 is written. Areas off the slide are its background.

VALIS warps twice (matrix, then field, each bicubic); this warps once with the same mapping, so its pixels are a
little sharper and within a few levels of VALIS's, in the same place."""
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, Signal

from . import sessionlog

TILE = 512                              # stored tile
BLOCK = 1024                            # area warped at once (2 x 2 tiles)
QUALITY = 90
MIN_LEVEL = 1024                        # the pyramid goes down to the last level at least this big (long side)
PART = "~diva-exporting"                # files being written (in the chosen folder), moved into place when done


class Cancelled(Exception):
    pass


class Warp:
    """Slide i's warp (0 = the reference) from an alignment's arrays: `source` gives where output pixels come from."""

    def __init__(self, data, i):
        g = lambda k: np.asarray(data[f"w{i}_{k}"])  # noqa: E731
        q = float(data[f"w{i}_dxdy_q"]) if f"w{i}_dxdy_q" in data else 1.0
        self.M, self.s = g("M").astype(np.float64), g("s").astype(np.float64)
        self.dxdy = g("dxdy").astype(np.float32) / np.float32(q)
        x, y, w, h = (float(v) for v in g("crop"))
        self.crop_xy, self.size = (x, y), (int(round(w)), int(round(h)))
        self.wh = g("wh").astype(np.float64)
        self.origin = g("origin").astype(np.float64)
        self.bg = tuple(int(round(v)) for v in g("bg"))

    def source(self, x0, y0, w, h):
        """(mx, my) float64 (h, w): where output px (x0.., y0..) come from on the slide, in VALIS's frame (DIVA's
        level-0 px minus `origin`)."""
        import cv2
        qx = np.arange(x0, x0 + w, dtype=np.float64) + self.crop_xy[0]
        qy = np.arange(y0, y0 + h, dtype=np.float64) + self.crop_xy[1]
        rx, ry = np.meshgrid(qx, qy)
        if self.dxdy.size:
            ux = ((qx + 0.5) / self.s[0] - 0.5).astype(np.float32)
            uy = ((qy + 0.5) / self.s[1] - 0.5).astype(np.float32)
            mx, my = np.meshgrid(ux, uy)
            rx = rx + cv2.remap(self.dxdy[0], mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            ry = ry + cv2.remap(self.dxdy[1], mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        M = self.M
        d = M[2, 0] * rx + M[2, 1] * ry + M[2, 2]
        return (M[0, 0] * rx + M[0, 1] * ry + M[0, 2]) / d, (M[1, 0] * rx + M[1, 1] * ry + M[1, 2]) / d


def _read(slide, warp, x, y, w, h):
    """RGB (h, w, 3) of the slide's level 0 from (x, y) in VALIS's frame; outside that frame the background."""
    out = np.empty((h, w, 3), np.uint8)
    out[:] = warp.bg
    fw, fh = warp.wh
    x0, y0, x1, y1 = max(0, x), max(0, y), min(int(fw), x + w), min(int(fh), y + h)
    if x1 <= x0 or y1 <= y0:
        return out
    ox, oy = (int(round(v)) for v in warp.origin)
    rw, rh, data = slide._read_stored(0, x0 + ox, y0 + oy, x1 - x0, y1 - y0, False)   # stored pixels, never ICC
    out[y0 - y:y0 - y + rh, x0 - x:x0 - x + rw] = np.frombuffer(data, np.uint8).reshape(rh, rw, 4)[:, :, 2::-1]
    return out


def _block(slide, warp, x0, y0, w, h):
    """The output block (h, w, 3) at (x0, y0)."""
    import cv2
    mx, my = warp.source(x0, y0, w, h)
    fw, fh = warp.wh
    inside = (mx > -3) & (my > -3) & (mx < fw + 2) & (my < fh + 2)
    if not inside.any():
        out = np.empty((h, w, 3), np.uint8)
        out[:] = warp.bg
        return out
    bx, by = int(np.floor(mx[inside].min())) - 2, int(np.floor(my[inside].min())) - 2
    bw, bh = int(np.ceil(mx[inside].max())) + 3 - bx, int(np.ceil(my[inside].max())) + 3 - by
    region = _read(slide, warp, bx, by, bw, bh)
    return cv2.remap(region, (mx - bx).astype(np.float32), (my - by).astype(np.float32), cv2.INTER_CUBIC,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=warp.bg)


def _tiles(rows, bg):
    """The 512 px tiles across `rows` (up to 512 tall), padded with the background to full tiles."""
    h, w = rows.shape[:2]
    out = []
    for x in range(0, w, TILE):
        t = rows[:, x:x + TILE]
        if t.shape[:2] != (TILE, TILE):
            full = np.empty((TILE, TILE, 3), np.uint8)
            full[:] = bg
            full[:t.shape[0], :t.shape[1]] = t
            t = full
        out.append(t)
    return out


def _encode(tile):
    import imagecodecs
    return imagecodecs.jpeg8_encode(np.ascontiguousarray(tile), level=QUALITY, colorspace="RGB",
                                    outcolorspace="YCBCR", subsampling=(2, 2))


def _halve(rows, w, h):
    import cv2
    return cv2.resize(rows, (w, h), interpolation=cv2.INTER_AREA)


class _Level:
    """A smaller pyramid level, made from the rows of the one above as they pass; its tiles kept compressed."""

    def __init__(self, w, h, bg, pool, below):
        self.w, self.h, self.bg, self.pool, self.below = w, h, bg, pool, below
        self.pending = np.zeros((0, w, 3), np.uint8)
        self.done_rows = 0
        self.tiles = []                                 # futures of JPEG bytes, row by row

    def push(self, rows):
        self.pending = np.concatenate([self.pending, rows]) if len(self.pending) else rows
        while len(self.pending) >= 2 * TILE:
            self._emit(self.pending[:2 * TILE])
            self.pending = self.pending[2 * TILE:]

    def finish(self):
        rest = self.pending[:self.h - self.done_rows]
        if len(rest):
            self._emit(rest)
        self.pending = self.pending[:0]
        if self.below is not None:
            self.below.finish()

    def _emit(self, chunk):
        for y in range(0, len(chunk), TILE):
            self.tiles += [self.pool.submit(_encode, t) for t in _tiles(chunk[y:y + TILE], self.bg)]
        self.done_rows += len(chunk)
        if self.below is not None:
            b = self.below
            self.below.push(_halve(chunk, b.w, min(b.h - b.rows_in, (len(chunk) + 1) // 2)))
            b.rows_in += min(b.h - b.rows_in, (len(chunk) + 1) // 2)

    rows_in = 0                                         # rows pushed in from above so far

    def iter_bytes(self):
        for f in self.tiles:
            yield f.result()


def level_sizes(w, h):
    sizes = [(w, h)]
    while max(sizes[-1]) // 2 >= MIN_LEVEL:
        pw, ph = sizes[-1]
        sizes.append(((pw + 1) // 2, (ph + 1) // 2))
    return sizes


def write(slide, warp, dst, mpp, progress=None, cancelled=None, threads=None):
    """Write `slide` (DIVA's, open) moved by `warp` to `dst` (.ome.tiff). progress(fraction) as it goes;
    canceled() true: stop (raises Canceled, the half-written file removed)."""
    import tifffile
    slide.open()
    if slide.error:
        raise RuntimeError(slide.error)
    W, H = warp.size
    sizes = level_sizes(W, H)
    threads = threads or min(8, os.cpu_count() or 4)
    pool = ThreadPoolExecutor(threads, thread_name_prefix="align-export")
    below = None
    for w, h in reversed(sizes[1:]):
        below = _Level(w, h, warp.bg, pool, below)
    top = below                                          # level 1 (None for a single level)

    def band(by):
        bh = min(BLOCK, H - by)
        return bh, [(bx, pool.submit(_block_tiles, slide, warp, bx, by, min(BLOCK, W - bx), bh))
                    for bx in range(0, W, BLOCK)]

    def level0():
        nxt = band(0)
        for by in range(0, H, BLOCK):
            bh, futs = nxt
            if by + BLOCK < H:
                nxt = band(by + BLOCK)                   # the next band reads while this one is written
            rows = np.empty((bh, W, 3), np.uint8) if top is not None else None
            tile_rows = [[] for _ in range((bh + TILE - 1) // TILE)]
            for bx, f in futs:
                if cancelled is not None and cancelled():
                    for _, g in nxt[1]:
                        g.cancel()
                    raise Cancelled()
                img, enc = f.result()
                if rows is not None:
                    rows[:, bx:bx + img.shape[1]] = img
                for r, row in enumerate(enc):
                    tile_rows[r] += row
            if top is not None:                          # (before the tiles: after the last one, tifffile
                n = min(top.h - top.rows_in, (bh + 1) // 2)  # doesn't come back for more)
                top.push(_halve(rows, top.w, n))
                top.rows_in += n
            if progress is not None:
                progress(min(1.0, (by + bh) / H))
            for row in tile_rows:
                yield from row

    dst = Path(dst)
    opts = dict(tile=(TILE, TILE), photometric="rgb", compression="jpeg", subsampling=(2, 2), dtype=np.uint8)
    try:
        with tifffile.TiffWriter(dst, bigtiff=True, ome=True) as tif:
            tif.write(level0(), shape=(H, W, 3), subifds=len(sizes) - 1, resolutionunit="CENTIMETER",
                      resolution=(1e4 / mpp, 1e4 / mpp),
                      metadata={"axes": "YXS", "Name": dst.name.split(".")[0], "PhysicalSizeX": mpp,
                                "PhysicalSizeXUnit": "µm", "PhysicalSizeY": mpp, "PhysicalSizeYUnit": "µm"},
                      software="DIVA", **opts)
            if top is not None:
                top.finish()
            lv = top
            while lv is not None:
                tif.write(lv.iter_bytes(), shape=(lv.h, lv.w, 3), subfiletype=1, metadata=None,
                          resolutionunit="CENTIMETER",
                          resolution=(1e4 / mpp * lv.w / W, 1e4 / mpp * lv.h / H), **opts)
                lv = lv.below
    except BaseException:
        pool.shutdown(wait=True, cancel_futures=True)
        try:
            dst.unlink()
        except OSError:
            pass
        raise
    pool.shutdown(wait=True)


def _block_tiles(slide, warp, x0, y0, w, h):
    """A block and its tiles' JPEG bytes, row by row."""
    img = _block(slide, warp, x0, y0, w, h)
    return img, [[_encode(t) for t in _tiles(img[y:y + TILE], warp.bg)] for y in range(0, h, TILE)]


def can_export(data):
    """Whether an alignment's arrays hold the warps (alignments made before DIVA 0.3.0 don't)."""
    return data is not None and "w0_M" in data


class ExportJob(QObject):
    """Write an alignment's slides aligned, one after another, on a thread of its own. Signals (queued to the
    interface thread): step(index in `which`, text e.g. "43 %"), done(files written, seconds),
    failed(message, canceled). Files go to `folder`/~diva-exporting first and are moved into place when each is
    complete; Cancel removes the one being written."""
    step = Signal(int, str)
    done = Signal(list, float)
    failed = Signal(str, bool)

    def __init__(self, a, data, folder, which, parent=None):
        """`a`: the alignment (AlignStore), `data` its arrays, `which` the indexes of the slides to write (0 = the
        reference)."""
        super().__init__(parent)
        self.a, self.data, self.folder, self.which = a, data, Path(folder), list(which)
        self.names = [image_file(a, i) for i in self.which]
        self.cancelled = False
        self.thread = None

    def start(self):
        self.thread = threading.Thread(target=self._run, name="align-export", daemon=True)
        self.thread.start()
        sessionlog.log("job", f"exporting {len(self.which)} aligned images to {self.folder}")

    def cancel(self):
        self.cancelled = True

    def running(self):
        return self.thread is not None and self.thread.is_alive()

    def _run(self):
        import time
        from . import slides as slides_mod
        t0 = time.time()
        part = self.folder / PART
        done = []
        try:
            mpp = float((self.a.get("report") or {}).get("mpp", [0.5])[0] or 0.5)
            part.mkdir(parents=True, exist_ok=True)
            for k, (i, name) in enumerate(zip(self.which, self.names)):
                info = self.a["slides"][i]
                if not Path(info["path"]).exists():
                    raise RuntimeError(f"{info['name']}: file not found")
                self.step.emit(k, "")
                sl = slides_mod.RealSlide(info["path"])
                last = [-1]

                def progress(f, k=k):
                    pc = int(f * 100)
                    if pc != last[0]:
                        last[0] = pc
                        self.step.emit(k, f"{pc} %")
                write(sl, Warp(self.data, i), part / name, mpp, progress, lambda: self.cancelled)
                os.replace(part / name, self.folder / name)
                done.append(str(self.folder / name))
        except Cancelled:
            self._clean(part)
            self.failed.emit("Canceled", True)
            return
        except Exception as e:
            sessionlog.failure("exporting aligned images", e)
            self._clean(part)
            self.failed.emit(str(e) or type(e).__name__, False)
            return
        self._clean(part)
        self.done.emit(done, time.time() - t0)

    @staticmethod
    def _clean(part):
        import shutil
        shutil.rmtree(part, ignore_errors=True)


def image_file(a, i):
    """Slide i's aligned image's file name (kept with the alignment since DIVA 0.2.2)."""
    s = a["slides"][i]
    if s.get("image"):
        return s["image"]
    stem = Path(s["name"]).name.split(".")[0]
    return f"{stem}_{i}_aligned.ome.tiff"
