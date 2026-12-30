"""Real whole-slide images: SVS, DICOM WSI and OME-TIFF first, plus the other formats OpenSlide reads.

Readers: OpenSlide for SVS, DICOM and the vendor formats; TiffSlide (tifffile) for OME-TIFF,
which OpenSlide doesn't read. Both have the same API, so a RealSlide just holds whichever
opened the file. A DICOM WSI is a folder of .dcm files (one per pyramid level and
associated image), so a slide's path can be that folder.

A RealSlide opens its file on first use and reads tiles on demand. Tiles are
decoded on background threads (TileLoader), kept in a memory-capped cache, and
drawn by slide_item.TiledSlideItem at the pyramid level that matches the zoom.
Thumbnails for the slide list and the overview load in the background too
(ThumbnailLoader), so the database never waits on a file.
"""
import math
import threading
from collections import OrderedDict
from pathlib import Path

from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPixmap

try:
    import openslide
    from PIL import Image
except ImportError:          # the app still runs (synthetic slides only) without OpenSlide
    openslide = None
try:
    import tiffslide
except ImportError:          # OME-TIFF then can't be read
    tiffslide = None
try:
    import wsidicom
except ImportError:          # DICOM falls back to OpenSlide only
    wsidicom = None
try:
    import lamelle           # MRXS and the formats DIVA has no reader of its own for (see _LamelleSlide)
except ImportError:          # not installed, or a processor without AVX2: OpenSlide reads those formats
    lamelle = None

TILE = 512                                   # tile edge, in pixels of the level it is read from
CACHE_BYTES = None                           # decoded tiles kept in memory; None: sized from RAM (_cache_bytes)
SAMPLE_DIR = Path(__file__).resolve().parent.parent / "data" / "sample-slides"

# File types DIVA offers to open. (.tif/.tiff cover OME-TIFF and the generic, Philips, Ventana, Huron and
# Trestle TIFF variants.) .vsi, .czi, .isyntax and .kfb are read by lamelle only.
SLIDE_EXTENSIONS = (".svs", ".dcm", ".tif", ".tiff", ".ndpi", ".vms", ".vmu", ".scn", ".mrxs", ".bif", ".svslide",
                    ".vsi", ".czi", ".isyntax", ".kfb")
OWN_READERS = ("SVS", "NDPI")                 # (with DICOM and OME-TIFF) tiles read by DIVA's own readers
VENDOR_NAMES = {"aperio": "Aperio", "hamamatsu": "Hamamatsu", "leica": "Leica", "mirax": "3DHISTECH",
                "philips": "Philips", "ventana": "Roche Ventana", "generic-tiff": "Generic TIFF",
                "trestle": "Trestle", "sakura": "Sakura", "synthetic": "Synthetic", "dicom": "DICOM",
                "zeiss": "Zeiss", "huron": "Huron", "olympus": "Olympus", "3dhistech": "3DHISTECH",
                "kfbio": "KFBio", "argos": "ARGOS", "roche": "Roche Ventana"}
FORMAT_BY_EXT = {".svs": "SVS", ".ndpi": "NDPI", ".scn": "SCN", ".bif": "BIF", ".mrxs": "MRXS",
                 ".vms": "VMS", ".vmu": "VMU", ".svslide": "SVSLIDE", ".tif": "TIFF", ".tiff": "TIFF",
                 ".vsi": "VSI", ".czi": "CZI", ".isyntax": "iSyntax", ".kfb": "KFB"}


def available():
    return openslide is not None


def _is_ome(path):
    n = path.name.lower()
    return n.endswith(".ome.tif") or n.endswith(".ome.tiff")


def _dicom_files(folder):
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".dcm")


def _map_file(path):
    """The file mapped read-only, as a memoryview (slicing it copies nothing and needs no file calls, so tile
    threads read without Python's GIL); None if it can't be mapped. The map holds its own handle."""
    import mmap
    try:
        with open(path, "rb") as f:
            return memoryview(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ))
    except (OSError, ValueError):
        return None


def _bgrx(pil):
    """PIL image -> (width, height, bytes) as 32-bit B, G, R, x pixels: the native pixel order of most
    displays (Qt's Format_RGB32, Windows bitmaps). No interface code involved."""
    if pil.mode != "RGB":
        pil = pil.convert("RGB")
    w, h = pil.size
    return w, h, pil.tobytes("raw", "BGRX")


def _resize_bgrx(data, w, h, w2, h2, background):
    """BGRx pixels (w x h) cropped or padded with `background` to w2 x h2."""
    import numpy as np
    a = np.frombuffer(data, np.uint8).reshape(h, w, 4)
    out = np.empty((h2, w2, 4), np.uint8)
    out[..., 0], out[..., 1], out[..., 2], out[..., 3] = background[2], background[1], background[0], 255
    out[:min(h, h2), :min(w, w2)] = a[:h2, :w2]
    return out.tobytes()


def _shrink_bgrx(data, w, h, w2, h2):
    """BGRx pixels (w x h) averaged 2 x 2 down to w2 x h2 (at an odd edge, the last pixels repeat)."""
    import numpy as np
    a = np.frombuffer(data, np.uint8).reshape(h, w, 4).astype(np.uint16)
    a = np.pad(a, ((0, max(0, 2 * h2 - h)), (0, max(0, 2 * w2 - w)), (0, 0)), mode="edge")[:2 * h2, :2 * w2]
    out = ((a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2] + 2) // 4).astype(np.uint8)
    out[..., 3] = 255
    return out.tobytes()


def qimage_array(img):
    """`img`'s pixels (QImage) as an (height, width, bytes per pixel) uint8 array, without the row padding:
    a view of the image's memory, so keep `img` alive while using it (copy to keep the pixels)."""
    import numpy as np
    h, w, bpl, d = img.height(), img.width(), img.bytesPerLine(), img.depth() // 8
    return np.frombuffer(img.constBits(), np.uint8, count=h * bpl).reshape(h, bpl)[:, :w * d].reshape(h, w, d)


def _qimage_bgrx(tile):
    """(width, height, BGRx bytes) -> QImage that Qt draws without converting (on the worker thread)."""
    w, h, data = tile
    return QImage(data, w, h, 4 * w, QImage.Format_RGB32).copy()


_OS_CACHE = None


def _openslide_cache():
    """One OpenSlide decode cache shared by all open slides (instead of one per slide). It helps when
    DIVA's 512-px tiles straddle a file's own smaller tiles; DIVA keeps its own decoded tiles anyway."""
    global _OS_CACHE
    if _OS_CACHE is None:
        _OS_CACHE = openslide.OpenSlideCache(128 * 1024 * 1024)
    return _OS_CACHE


def _to_qimage(pil):
    """PIL image -> QImage (RGB). Transparent areas are left to the caller."""
    if pil.mode != "RGB":
        pil = pil.convert("RGB")
    w, h = pil.size
    data = pil.tobytes("raw", "RGB")
    return QImage(data, w, h, 3 * w, QImage.Format_RGB888).copy()     # copy: own the pixels


def _num(props, key):
    """A numeric property, or None (OpenSlide gives strings, TiffSlide numbers or None)."""
    try:
        v = props.get(key)
        return float(v) if v not in (None, "") else None
    except (TypeError, ValueError):
        return None


class _WsiDicomSlide:
    """wsidicom behind the OpenSlide API, for DICOM slides OpenSlide can't decode
    (for example JPEG 2000 with YBR_FULL_422 color)."""

    def __init__(self, folder):
        self.w = wsidicom.WsiDicom.open(folder)
        # Tile reads run in parallel: wsidicom locks its own file reads (an RLock per file) and its frame
        # caches, so decoding (JPEG 2000 especially, the slow part) happens on several threads at once.
        # Checked: parallel reads return the same pixels as one-at-a-time reads. The lock below is only
        # for the thumbnail and label.
        self._lock = threading.Lock()
        self.levels = list(self.w.levels)
        base = self.levels[0].size.width
        self.dimensions = (self.levels[0].size.width, self.levels[0].size.height)
        self.level_count = len(self.levels)
        self.level_dimensions = [(l.size.width, l.size.height) for l in self.levels]
        self.level_downsamples = [base / l.size.width for l in self.levels]
        mpp = self.w.mpp
        self.properties = {openslide.PROPERTY_NAME_MPP_X: str(mpp.width), openslide.PROPERTY_NAME_MPP_Y: str(mpp.height),
                           openslide.PROPERTY_NAME_VENDOR: "dicom"}
        self.associated_images = {}
        try:
            if self.w.labels:
                self.associated_images["label"] = self.w.read_label()
        except Exception:
            pass
        self.color_profile = None
        try:
            icc = self.w.metadata.pyramid.optical_paths[0].icc_profile
            if icc:
                from PIL import ImageCms
                import io
                self.color_profile = ImageCms.ImageCmsProfile(io.BytesIO(icc))
        except Exception:
            pass

    def get_best_level_for_downsample(self, ds):
        best = 0
        for i, d in enumerate(self.level_downsamples):
            if d <= ds * 1.001:
                best = i
        return best

    def read_region(self, location, level, size):
        ds = self.level_downsamples[level]
        return self.w.read_region((int(location[0] / ds), int(location[1] / ds)), self.levels[level].level, size)

    def get_thumbnail(self, size):
        with self._lock:
            img = self.w.read_thumbnail(size)
        img.thumbnail(size)
        return img


J2K_TIFF = {33003, 33004, 33005, 34712}         # JPEG 2000 compression codes in TIFF (Aperio, Bio-Formats)


def _half_region(x0, y0, w, h, tw, th, lw, lh, across, down, decode_half, background):
    """BGRx bytes of a region of a level shown at half size, (ceil(w/2), ceil(h/2)) pixels, built from
    stored tiles decoded at half resolution: `decode_half(tx, ty)` gives a stored tile at half size
    (JPEG 2000 can do that directly, see RealSlide._add_half_levels) or None for none stored.
    `x0`, `y0`, `tw`, `th` are even, so every stored tile lands on whole half-size pixels."""
    from .tilepaint import Canvas
    hw, hh = (w + 1) // 2, (h + 1) // 2
    c = Canvas(hw, hh)
    for ty in range(max(0, y0 // th), min(down, -(-(y0 + h) // th))):
        for tx in range(max(0, x0 // tw), min(across, -(-(x0 + w) // tw))):
            ax0, ay0 = max(x0, tx * tw), max(y0, ty * th)
            ax1, ay1 = min(x0 + w, (tx + 1) * tw, lw), min(y0 + h, (ty + 1) * th, lh)
            if ax1 <= ax0 or ay1 <= ay0:
                continue
            seg = decode_half(tx, ty)
            if seg is None:
                continue
            ox, oy = tx * tw // 2, ty * th // 2                 # the stored tile's corner, half-size pixels
            hx0, hy0, hx1, hy1 = ax0 // 2, ay0 // 2, (ax1 + 1) // 2, (ay1 + 1) // 2
            hx1, hy1 = min(hx1, ox + seg.shape[1], x0 // 2 + hw), min(hy1, oy + seg.shape[0], y0 // 2 + hh)
            c.put(seg, hy0 - y0 // 2, hx0 - x0 // 2, hy0 - oy, hx0 - ox, hy1 - hy0, hx1 - hx0)
    return c.done(background)


class _DirectTiles:
    """The stored tiles of a tiled TIFF pyramid (OME-TIFF, Aperio SVS), read straight from the file.

    Why: zarr 3 routes every read through one shared asyncio loop, so DIVA's tile threads queue behind
    each other; and OpenSlide composites every region through its own drawing code, about 7-10 ms per
    512 px tile on the development laptop even when the tile is in its cache. Here the stored tiles
    that cover a region are read with a per-thread file handle, decoded by tifffile/imagecodecs (JPEG,
    JPEG 2000 and the rest; they release the GIL) and written straight into BGRx pixels. Measured:
    Leica-1 OME-TIFF 1.3 ms per tile with 6 threads (2.6 ms through zarr); CMU-1 SVS about 2.5 ms
    per tile on one thread (9.6 ms through OpenSlide). `pages[level]` is the TIFF page of each
    pyramid level, or None where this reader can't be used (then the caller reads it another way)."""

    def __init__(self, path, pages):
        self.path = str(path)
        self.layouts = [self._layout(p) for p in pages]
        self._local = threading.local()        # per reading thread: a file handle (no map), JPEG buffers
        self._mv = _map_file(self.path)        # the file mapped: a tile's bytes are a slice, read without the GIL

    def can(self, level):
        return 0 <= level < len(self.layouts) and self.layouts[level] is not None

    @staticmethod
    def _layout(page):
        """How a level's tiles are stored, or None for layouts read another way."""
        try:
            import numpy as np
            if page is None or not page.is_tiled or page.dtype != np.uint8:
                return None
            if page.photometric.name not in ("RGB", "MINISBLACK", "YCBCR"):
                return None
            spp = int(page.samplesperpixel)
            separate = page.planarconfig.name == "SEPARATE"
            if spp not in (1, 3, 4) or (separate and spp == 1) or int(page.imagedepth or 1) != 1:
                return None
            tw, th = int(page.tilewidth), int(page.tilelength)
            across = -(-int(page.imagewidth) // tw)
            down = -(-int(page.imagelength) // th)
            if len(page.dataoffsets) != across * down * (spp if separate else 1):
                return None
            jpeg = int(page.compression) == 7 and not separate and spp in (1, 3)
            cs = None
            if jpeg:                                # tifffile's own color-space choice (Aperio: RGB JPEG)
                import tifffile
                cs = tifffile.tifffile.jpeg_decode_colorspace(page.photometric, page.planarconfig,
                                                              page.extrasamples, page.is_jfif)
            return {"page": page, "tw": tw, "th": th, "across": across, "down": down, "spp": spp,
                    "separate": separate, "per_plane": across * down,
                    "lw": int(page.imagewidth), "lh": int(page.imagelength),
                    "j2k": int(page.compression) in J2K_TIFF and not separate and spp in (1, 3),
                    "jpeg": cs, "offsets": page.dataoffsets, "counts": page.databytecounts,
                    "tables": page.jpegtables}
        except Exception:
            return None

    def _file(self):
        f = getattr(self._local, "f", None)
        if f is None:
            f = self._local.f = open(self.path, "rb")
        return f

    def _bytes(self, offset, n):
        """n bytes of the file at offset: a slice of the map (no copy, no GIL), else read."""
        if self._mv is not None:
            return self._mv[offset:offset + n]
        f = self._file()
        f.seek(offset)
        return f.read(n)

    def _segment(self, page, index, d=None):
        """One stored tile (or plane of one), decoded: (th, tw, samples) uint8, or None if empty. JPEG tiles
        go straight to imagecodecs, into a buffer this thread keeps (tifffile's own decode as the fallback)."""
        n = page.databytecounts[index]
        if not n:
            return None
        data = self._bytes(page.dataoffsets[index], n)
        if d is not None and d["jpeg"] is not None:
            import imagecodecs
            import numpy as np
            shape = (d["th"], d["tw"], d["spp"]) if d["spp"] == 3 else (d["th"], d["tw"])
            bufs = getattr(self._local, "bufs", None)
            if bufs is None:
                bufs = self._local.bufs = {}
            buf = bufs.get(shape)
            if buf is None:
                buf = bufs[shape] = np.empty(shape, np.uint8)
            try:
                return imagecodecs.jpeg_decode(data, tables=d["tables"], colorspace=d["jpeg"][0],
                                               outcolorspace=d["jpeg"][1], out=buf)
            except Exception:                  # an odd tile (another size, ...): tifffile's way
                pass
        if d is not None and d["j2k"]:
            import imagecodecs
            return imagecodecs.jpeg2k_decode(data)
        seg = page.decode(bytes(data), index, jpegtables=page.jpegtables)[0]
        return seg.reshape(seg.shape[-3:])

    def read_half(self, level, x0, y0, w, h, background=(255, 255, 255)):
        """A region of a JPEG 2000 level at half size (see _half_region): each stored tile decoded at half
        resolution, about 3.7x faster than at full size."""
        import imagecodecs
        d = self.layouts[level]
        page = d["page"]

        def decode_half(tx, ty):
            i = ty * d["across"] + tx
            n = page.databytecounts[i]
            if not n:
                return None
            return imagecodecs.jpeg2k_decode(self._bytes(page.dataoffsets[i], n), skipres=1)

        return _half_region(x0, y0, w, h, d["tw"], d["th"], d["lw"], d["lh"], d["across"], d["down"],
                            decode_half, background)

    def read(self, level, x0, y0, w, h, background=(255, 255, 255)):
        """A region of `level` (level pixels) as a (h, w, 4) uint8 BGRx array; parts outside the image or
        without a stored tile are `background` (as OpenSlide composites them onto the glass color). The
        pixels go into the tile without the GIL (tilepaint), so tile threads don't queue for it."""
        from .tilepaint import Canvas
        d = self.layouts[level]
        page, tw, th, lw, lh = d["page"], d["tw"], d["th"], d["lw"], d["lh"]
        c = Canvas(w, h)
        for ty in range(max(0, y0 // th), min(d["down"], -(-(y0 + h) // th))):
            for tx in range(max(0, x0 // tw), min(d["across"], -(-(x0 + w) // tw))):
                # the part of this stored tile inside the region, in tile and in region coordinates
                ax0, ay0 = max(x0, tx * tw), max(y0, ty * th)
                ax1, ay1 = min(x0 + w, (tx + 1) * tw, lw), min(y0 + h, (ty + 1) * th, lh)
                if ax1 <= ax0 or ay1 <= ay0:
                    continue
                at = (ay0 - y0, ax0 - x0, ay0 - ty * th, ax0 - tx * tw, ay1 - ay0, ax1 - ax0)
                i = ty * d["across"] + tx
                if d["separate"]:
                    planes = [self._segment(page, p * d["per_plane"] + i) for p in range(3)]
                    if any(p is not None for p in planes):
                        if any(p is None for p in planes):      # a plane not stored: glass in its channel
                            c.fill(background, *at[:2], *at[4:])
                        for plane, seg in enumerate(planes):
                            if seg is not None:
                                c.put_plane(seg, plane, *at)
                        c.painted(*at[:2], *at[4:])
                else:
                    seg = self._segment(page, i, d)
                    if seg is not None:
                        c.put(seg, *at)
        return c.done(background)


class _DirectDicom:
    """A DICOM slide's stored frames (tiles), taken from wsidicom still encoded and decoded here with
    imagecodecs, straight into BGRx pixels. Same reasons as _DirectTiles: OpenSlide composites every
    region through its own drawing code (about 9 ms per 512 px tile on the development laptop), and
    wsidicom assembles regions through PIL. JPEG baseline and JPEG 2000 frames, 8-bit color or gray;
    any other level is read the old way.

    Frames bigger than DIVA's 512 px tiles (3DHISTECH writes 1024 px) serve several tiles each, so the
    last few decoded ones are kept (FRAME_CACHE), and a frame several threads want at once is decoded
    once: the others wait for it."""
    FRAME_CACHE = 48 * 2 ** 20
    JPEG = {"1.2.840.10008.1.2.4.50"}                                   # baseline JPEG
    J2K = {"1.2.840.10008.1.2.4.90", "1.2.840.10008.1.2.4.91",          # JPEG 2000 (lossless, lossy)
           "1.2.840.10008.1.2.4.201", "1.2.840.10008.1.2.4.202", "1.2.840.10008.1.2.4.203"}   # HTJ2K

    def __init__(self, w, level_dims):
        self.w = w
        self._frames = OrderedDict()            # (level, tx, ty) -> decoded frame (large frames only)
        self._frame_bytes = 0
        self._busy = {}                         # frame being decoded -> lock the other threads wait on
        self._lock = threading.Lock()
        self.layouts = []
        for lw, lh in level_dims:
            lv = next((l for l in w.levels if (l.size.width, l.size.height) == (lw, lh)), None)
            self.layouts.append(self._layout(lv))

    @classmethod
    def _layout(cls, lv):
        try:
            if lv is None:
                return None
            data = lv.default_instance.image_data
            ts = str(data.transfer_syntax)
            spp = int(data.samples_per_pixel)
            photo = str(data.photometric_interpretation)
            if (ts not in cls.JPEG and ts not in cls.J2K) or spp not in (1, 3) or int(data.bits) != 8:
                return None
            return {"level": lv, "tw": lv.tile_size.width, "th": lv.tile_size.height,
                    "lw": lv.size.width, "lh": lv.size.height, "j2k": ts in cls.J2K,
                    "rgb_jpeg": photo == "RGB" and ts in cls.JPEG}       # JPEG without YCbCr: say so
        except Exception:
            return None

    def can(self, level):
        return 0 <= level < len(self.layouts) and self.layouts[level] is not None

    def read(self, level, x0, y0, w, h, background=(255, 255, 255)):
        """A region of `level` as a (h, w, 4) uint8 BGRx array (painted without the GIL, see tilepaint)."""
        from .tilepaint import Canvas
        d = self.layouts[level]
        tw, th, lw, lh = d["tw"], d["th"], d["lw"], d["lh"]
        c = Canvas(w, h)
        for ty in range(max(0, y0 // th), min(-(-lh // th), -(-(y0 + h) // th))):
            for tx in range(max(0, x0 // tw), min(-(-lw // tw), -(-(x0 + w) // tw))):
                ax0, ay0 = max(x0, tx * tw), max(y0, ty * th)
                ax1, ay1 = min(x0 + w, (tx + 1) * tw, lw), min(y0 + h, (ty + 1) * th, lh)
                if ax1 <= ax0 or ay1 <= ay0:
                    continue
                seg = self._frame(level, d, tx, ty)
                c.put(seg, ay0 - y0, ax0 - x0, ay0 - ty * th, ax0 - tx * tw, ay1 - ay0, ax1 - ax0)
        return c.done(background)

    def read_half(self, level, x0, y0, w, h, background=(255, 255, 255)):
        """A region of a JPEG 2000 level at half size (see _half_region and _DirectTiles.read_half)."""
        import imagecodecs
        from wsidicom.geometry import Point
        d = self.layouts[level]
        lv = d["level"]

        def decode_half(tx, ty):
            return imagecodecs.jpeg2k_decode(lv.get_encoded_tile(Point(tx, ty), crop_to_image_boundary=False),
                                             skipres=1)

        return _half_region(x0, y0, w, h, d["tw"], d["th"], d["lw"], d["lh"], -(-d["lw"] // d["tw"]),
                            -(-d["lh"] // d["th"]), decode_half, background)

    def _decode(self, d, tx, ty):
        import imagecodecs
        from wsidicom.geometry import Point
        data = d["level"].get_encoded_tile(Point(tx, ty), crop_to_image_boundary=False)
        if d["j2k"]:
            return imagecodecs.jpeg2k_decode(data)
        if d["rgb_jpeg"]:
            return imagecodecs.jpeg_decode(data, colorspace="RGB", outcolorspace="RGB")
        return imagecodecs.jpeg_decode(data)

    def _frame(self, level, d, tx, ty):
        """A decoded frame; large ones through the small cache (see the class docstring)."""
        if d["tw"] <= TILE and d["th"] <= TILE:
            return self._decode(d, tx, ty)               # used by one DIVA tile only: nothing to share
        key = (level, tx, ty)
        while True:
            with self._lock:
                seg = self._frames.get(key)
                if seg is not None:
                    self._frames.move_to_end(key)
                    return seg
                wait = self._busy.get(key)
                if wait is None:
                    mine = self._busy[key] = threading.Lock()
                    mine.acquire()
                    break
            with wait:                                   # another thread is decoding it: wait, then look again
                pass
        try:
            seg = self._decode(d, tx, ty)
            with self._lock:
                self._frames[key] = seg
                self._frame_bytes += seg.nbytes
                while self._frame_bytes > self.FRAME_CACHE and len(self._frames) > 1:
                    _k, old = self._frames.popitem(last=False)
                    self._frame_bytes -= old.nbytes
            return seg
        finally:
            with self._lock:
                self._busy.pop(key, None)
            mine.release()


# ---------------------------------------------------------------- NDPI (Hamamatsu)
def _jpeg_markers(header):
    """[(marker, start, length)] of a JPEG header's segments, up to and including SOS."""
    import struct
    out, i = [], 2
    while i < len(header) - 4 and header[i] == 0xFF:
        m, n = header[i + 1], struct.unpack(">H", header[i + 2:i + 4])[0]
        out.append((m, i, n))
        if m == 0xDA:
            break
        i += 2 + n
    return out


def _jpeg_header_for(header, w, h, restart_mcus):
    """A JPEG header with its frame size set to w x h and its restart interval to `restart_mcus`."""
    import struct
    b = bytearray(header)
    has_dri = False
    for m, i, _n in _jpeg_markers(b):
        if m in (0xC0, 0xC1):
            b[i + 5:i + 9] = struct.pack(">HH", h, w)
        elif m == 0xDD:
            b[i + 4:i + 6] = struct.pack(">H", restart_mcus)
            has_dri = True
    if not has_dri:
        sos = next(i for m, i, _n in _jpeg_markers(b) if m == 0xDA)
        b[sos:sos] = b"\xff\xdd\x00\x04" + struct.pack(">H", restart_mcus)
    return bytes(b)


def _jpeg_mcu(header):
    """(MCU width, MCU height) in pixels, from the header's sampling factors."""
    for m, i, _n in _jpeg_markers(header):
        if m in (0xC0, 0xC1):
            samp = header[i + 11]
            return 8 * (samp >> 4), 8 * (samp & 15)
    return 8, 8


class _DirectNdpi:
    """Hamamatsu NDPI read directly, much faster than through OpenSlide.

    An NDPI level is one huge JPEG. Restart markers split it into thin strips that can be decoded on
    their own (2048 x 8 px on CMU-1.ndpi, 3840 x 8 on Hamamatsu-2.ndpi), and TIFF tag 65426 lists where
    each starts (tifffile hands them out as tiles). OpenSlide decodes every strip as its own small
    JPEG: a 512 px DIVA tile is 64 decodes, about 250-300 ms on the development laptop.

    Here one column of strips, 512 rows tall, is joined into a single JPEG (the file's JPEG header with
    the block's size and restart interval, the strips' data with their restart markers renumbered in
    order) and decoded in one call: 4-15 ms for a block that holds 4 to 7 DIVA tiles, the same pixels as
    OpenSlide. The last few decoded blocks are kept, and a block several threads want at once is
    decoded once. OpenSlide's in-between levels (CMU-1.ndpi stores only every fourth size) are read
    from the next larger stored level, decoded at half size by libjpeg (DCT scaling), as OpenSlide does.
    Levels this can't read (no restart markers, an unusual layout) are left to OpenSlide."""
    BLOCK_ROWS = 512                   # rows of output per decoded block
    CACHE = 96 * 2 ** 20               # decoded blocks kept (a 2048 x 512 block is 3 MB)

    def __init__(self, path, level_dims):
        import tifffile
        self.path = str(path)
        self._tf = tifffile.TiffFile(self.path)
        if not self._tf.is_ndpi:
            raise ValueError("not an NDPI file")
        pages = [pg for pg in self._tf.pages if pg.is_tiled and pg.compression == 7 and pg.jpegheader]
        self.layouts = []
        for lw, lh in level_dims:
            lay = None
            for scale in (1, 2):                    # a stored level of that size first; else half of a larger one
                for pg in pages:
                    if (-(-int(pg.imagewidth) // scale), -(-int(pg.imagelength) // scale)) == (lw, lh):
                        lay = self._layout(pg, scale, lw, lh)
                        if lay is not None:
                            break
                if lay is not None:
                    break
            self.layouts.append(lay)
        self._local = threading.local()
        self._mv = _map_file(self.path)          # strips sliced from the map: no file calls, no GIL
        self._blocks = OrderedDict()
        self._block_bytes = 0
        self._busy = {}
        self._lock = threading.Lock()

    @staticmethod
    def _layout(pg, scale, lw, lh):
        try:
            tw, th = int(pg.tilewidth), int(pg.tilelength)
            hdr = bytes(pg.jpegheader)
            mw, mh = _jpeg_mcu(hdr)
            across, down = -(-int(pg.imagewidth) // tw), -(-int(pg.imagelength) // th)
            if (len(pg.dataoffsets) != across * down or tw % mw or th % mh
                    or int(pg.samplesperpixel) != 3 or (_DirectNdpi.BLOCK_ROWS * scale) % th):
                return None
            return {"page": pg, "scale": scale, "tw": tw, "th": th, "across": across, "down": down, "hdr": hdr,
                    "mcu": mw, "pw": int(pg.imagewidth), "ph": int(pg.imagelength), "lw": lw, "lh": lh}
        except Exception:
            return None

    def can(self, level):
        return 0 <= level < len(self.layouts) and self.layouts[level] is not None

    def _file(self):
        f = getattr(self._local, "f", None)
        if f is None:
            f = self._local.f = open(self.path, "rb")
        return f

    def _decode_block(self, d, bx, by):
        """Strip column `bx`, block row `by`: one JPEG, decoded (at half size for a 2x level)."""
        import imagecodecs
        pg, tw, th, scale = d["page"], d["tw"], d["th"], d["scale"]
        rows = self.BLOCK_ROWS * scale // th                     # strip rows per block, in the stored level
        r0 = by * rows
        r1 = min(d["down"], r0 + rows)
        width = min(tw, d["pw"] - bx * tw)
        width = -(-width // d["mcu"]) * d["mcu"]                 # whole MCUs
        mv = self._mv
        f = self._file() if mv is None else None
        parts = []
        for k, r in enumerate(range(r0, r1)):
            i = r * d["across"] + bx
            n = pg.databytecounts[i]
            if mv is not None:
                seg = mv[pg.dataoffsets[i]:pg.dataoffsets[i] + n]
            else:
                f.seek(pg.dataoffsets[i])
                seg = f.read(n)
            if len(seg) >= 2 and seg[-2] == 0xFF and (0xD0 <= seg[-1] <= 0xD7 or seg[-1] == 0xD9):
                seg = seg[:-2]                                    # its own restart marker (or end of image)
            parts.append(seg)
            if r < r1 - 1:
                parts.append(bytes((0xFF, 0xD0 + k % 8)))         # renumbered: 0, 1, ... 7, 0, ...
        data = _jpeg_header_for(d["hdr"], width, (r1 - r0) * th, width // d["mcu"]) + b"".join(parts) + b"\xff\xd9"
        return imagecodecs.jpeg8_decode(data, scale=scale if scale > 1 else None)

    def _block(self, level, d, bx, by):
        key = (level, bx, by)
        while True:
            with self._lock:
                got = self._blocks.get(key)
                if got is not None:
                    self._blocks.move_to_end(key)
                    return got
                wait = self._busy.get(key)
                if wait is None:
                    mine = self._busy[key] = threading.Lock()
                    mine.acquire()
                    break
            with wait:                                           # another thread is decoding it
                pass
        try:
            got = self._decode_block(d, bx, by)
            with self._lock:
                self._blocks[key] = got
                self._block_bytes += got.nbytes
                while self._block_bytes > self.CACHE and len(self._blocks) > 1:
                    _k, old = self._blocks.popitem(last=False)
                    self._block_bytes -= old.nbytes
            return got
        finally:
            with self._lock:
                self._busy.pop(key, None)
            mine.release()

    def read(self, level, x0, y0, w, h, background=(255, 255, 255)):
        """A region of `level` (its pixels) as a (h, w, 4) uint8 BGRx array (painted without the GIL)."""
        from .tilepaint import Canvas
        d = self.layouts[level]
        scale = d["scale"]
        bw = d["tw"] // scale                                    # block size in this level's pixels
        bh = self.BLOCK_ROWS
        lw, lh = d["lw"], d["lh"]
        c = Canvas(w, h)
        for by in range(max(0, y0 // bh), -(-min(lh, y0 + h) // bh)):
            for bx in range(max(0, x0 // bw), -(-min(lw, x0 + w) // bw)):
                blk = self._block(level, d, bx, by)
                ax0, ay0 = max(x0, bx * bw), max(y0, by * bh)
                ax1 = min(x0 + w, bx * bw + blk.shape[1], lw)
                ay1 = min(y0 + h, by * bh + blk.shape[0], lh)
                if ax1 <= ax0 or ay1 <= ay0:
                    continue
                c.put(blk, ay0 - y0, ax0 - x0, ay0 - by * bh, ax0 - bx * bw, ay1 - ay0, ax1 - ax0)
        return c.done(background)


class _OmeTiffSlide:
    """OME-TIFF read directly with tifffile + zarr, behind the OpenSlide API.

    Handles what Bio-Formats and QuPath write: a pyramid of sub-resolutions (SubIFDs) per image,
    RGB stored interleaved (YXS) or as separate planes (SYX), and extra images such as a macro
    or label photo. The biggest image is the slide; the others become associated images."""
    UNITS = {"µm": 1.0, "um": 1.0, "nm": 1e-3, "mm": 1e3, "cm": 1e4, "m": 1e6}

    def __init__(self, path):
        import tifffile
        import zarr
        import xml.etree.ElementTree as ET
        self.tf = tifffile.TiffFile(path)
        if not self.tf.is_ome:
            raise ValueError("not an OME-TIFF")
        series = list(self.tf.series)

        def plane(s):
            return s.shape[s.axes.index("Y")] * s.shape[s.axes.index("X")]

        main = max(range(len(series)), key=lambda i: plane(series[i]))
        s = series[main]
        extra = [a for a in s.axes if a not in "SYX"]
        if any(s.shape[s.axes.index(a)] != 1 for a in extra):
            raise NotImplementedError(f"OME-TIFF with axes {s.axes} (only brightfield RGB is supported for now)")
        self.axes = s.axes
        self.path = str(path)
        self._series = s
        self.arrays = [zarr.open(s.aszarr(level=i), mode="r") for i in range(len(s.levels))]   # fallback reads
        self._tiles = _DirectTiles(path, [lv.keyframe for lv in s.levels])
        dims = [(lv.shape[s.axes.index("X")], lv.shape[s.axes.index("Y")]) for lv in s.levels]
        self.dimensions = dims[0]
        self.level_count = len(dims)
        self.level_dimensions = dims
        self.level_downsamples = [dims[0][0] / d[0] for d in dims]
        self._lock = threading.Lock()

        # pixel size and objective from the OME-XML
        props = {openslide.PROPERTY_NAME_VENDOR: "ome-tiff"}
        try:
            root = ET.fromstring(self.tf.ome_metadata)
            ns = root.tag.split("}")[0] + "}" if root.tag.startswith("{") else ""
            images = root.findall(f"{ns}Image")
            px = images[main].find(f"{ns}Pixels")
            for axis, key in (("X", openslide.PROPERTY_NAME_MPP_X), ("Y", openslide.PROPERTY_NAME_MPP_Y)):
                v = px.get(f"PhysicalSize{axis}")
                if v:
                    props[key] = str(float(v) * self.UNITS.get(px.get(f"PhysicalSize{axis}Unit", "µm"), 1.0))
            mags = {o.get("ID"): o.get("NominalMagnification") for o in root.iter(f"{ns}Objective")}
            osets = images[main].find(f"{ns}ObjectiveSettings")
            mag = mags.get(osets.get("ID")) if osets is not None else None
            if mag is None and mags:
                mag = max((m for m in mags.values() if m), key=float, default=None)
            if mag:
                props[openslide.PROPERTY_NAME_OBJECTIVE_POWER] = mag
        except Exception:
            pass
        self.properties = props

        # the other images (macro, label) as associated images
        # coarse levels Bio-Formats writes as one-row JPEG strips decode very slowly piece by piece,
        # so small untiled levels are decoded whole, once, and kept (see _whole_level)
        self.tiled = [bool(lv.keyframe.is_tiled) for lv in s.levels]
        self._whole = {}
        self._whole_locks = [threading.Lock() for _ in s.levels]
        self.color_profile = None
        try:
            tag = s.levels[0].keyframe.tags.get(34675)            # InterColorProfile
            if tag is not None:
                from PIL import ImageCms
                import io
                self.color_profile = ImageCms.ImageCmsProfile(io.BytesIO(bytes(tag.value)))
        except Exception:
            pass
        self.associated_images = {}
        for i, other in enumerate(series):
            if i == main:
                continue
            name = (other.name or f"image {i}").lower()
            key = "label" if "label" in name or "barcode" in name else "macro" if "macro" in name or "overview" in name else name
            try:
                self.associated_images[key] = self._to_pil(other.levels[-1 if plane(other) > 4e7 else 0].asarray())
            except Exception:
                pass

    def read_bgrx(self, level, x0, y0, w, h, background=(255, 255, 255)):
        """A region of `level` (level pixels) as (w, h, BGRx bytes): tiled levels straight from the file
        (see _DirectTiles), small strip levels from their decoded copy; None: use read_region."""
        if self._tiles.can(level):
            return w, h, self._tiles.read(level, x0, y0, w, h, background)
        whole = self._whole_level(level)
        if whole is None:
            return None
        return w, h, self._bgrx_from_syx(whole, level, x0, y0, w, h, background)

    def _bgrx_from_syx(self, arr, level, x0, y0, w, h, background):
        """BGRx pixels ((h, w, 4) uint8 array) of a region of a whole decoded level (S/Y/X axes in this file's
        order), painted without the GIL (tilepaint)."""
        import numpy as np
        from .tilepaint import Canvas
        c = Canvas(w, h)
        lw, lh = self.level_dimensions[level]
        x1, y1 = min(lw, x0 + w), min(lh, y0 + h)
        if x1 <= max(0, x0) or y1 <= max(0, y0):
            return c.done(background)
        sl = {"Y": slice(max(0, y0), y1), "X": slice(max(0, x0), x1)}
        part = arr[tuple(sl.get(a, slice(None)) if a in "SYX" else 0 for a in self.axes)]   # other axes are 1
        axes = [a for a in self.axes if a in "SYX"]
        part = np.transpose(part, [axes.index(a) for a in "YXS" if a in axes])   # a view: painted with its strides
        c.put(part, max(0, y0) - y0, max(0, x0) - x0, 0, 0, y1 - max(0, y0), x1 - max(0, x0))
        return c.done(background)

    def _to_pil(self, arr):
        """An S/Y/X array (any order, maybe with singleton axes) -> RGB PIL image."""
        import numpy as np
        arr = np.squeeze(arr)
        axes = [a for a in self.axes if a in "SYX"] if arr.ndim == 3 else ["Y", "X"]
        if arr.ndim == 3 and axes.index("S") == 0:
            arr = np.moveaxis(arr, 0, -1)
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        return Image.fromarray(np.ascontiguousarray(arr[..., :3]), "RGB")

    def get_best_level_for_downsample(self, ds):
        best = 0
        for i, d in enumerate(self.level_downsamples):
            if d <= ds * 1.001:
                best = i
        return best

    WHOLE_MAX = 64e6            # decode untiled levels whole up to this many pixels (~190 MB of RGB)

    def _whole_level(self, level):
        """The whole level as an array, for small untiled levels; None for tiled or huge ones."""
        if self.tiled[level]:
            return None
        w, h = self.level_dimensions[level]
        if w * h > self.WHOLE_MAX:
            return None
        arr = self._whole.get(level)
        if arr is None:
            with self._whole_locks[level]:
                arr = self._whole.get(level)
                if arr is None:
                    try:            # tifffile decodes the many small strips on several threads
                        arr = self._series.levels[level].asarray(maxworkers=4)
                    except Exception:
                        arr = self.arrays[level][...]
                    self._whole[level] = arr
        return arr

    def prewarm(self):
        """Decode the untiled levels ahead of time (on a background thread when a slide opens)."""
        for lv in range(self.level_count - 1, -1, -1):
            self._whole_level(lv)

    def read_region(self, location, level, size):
        """Same as OpenSlide: `location` in level-0 pixels, `size` in pixels of `level`."""
        ds = self.level_downsamples[level]
        lw, lh = self.level_dimensions[level]
        x0, y0 = int(location[0] / ds), int(location[1] / ds)
        w, h = size
        out = Image.new("RGB", (w, h), "#ffffff")
        x1, y1 = min(lw, x0 + w), min(lh, y0 + h)
        if x1 <= max(0, x0) or y1 <= max(0, y0):
            return out
        sl = {"Y": slice(max(0, y0), y1), "X": slice(max(0, x0), x1)}
        idx = tuple(sl.get(a, slice(None)) for a in self.axes)
        whole = self._whole_level(level)
        arr = whole[idx] if whole is not None else self.arrays[level][idx]   # tifffile reads tiles thread-safely
        out.paste(self._to_pil(arr), (max(0, x0) - x0, max(0, y0) - y0))
        return out

    def get_thumbnail(self, size):
        # the smallest level whose long side is at least half the thumbnail's (decoding is the slow part)
        lv = self.level_count - 1
        while lv > 0 and max(self.level_dimensions[lv]) < max(size) / 2:
            lv -= 1
        whole = self._whole_level(lv)
        img = self._to_pil(whole if whole is not None else self.arrays[lv][...])
        img.thumbnail(size)
        return img


# ---------------------------------------------------------------- lamelle (MRXS and the formats DIVA doesn't read itself)
_LAMELLE_ENGINE = None


def _lamelle_engine():
    """One lamelle engine for the process: its decoded-tile cache (stored images bigger than DIVA's tiles, such
    as MRXS's, are decoded once for all the tiles they serve) and its decode threads."""
    global _LAMELLE_ENGINE
    if _LAMELLE_ENGINE is None:
        _LAMELLE_ENGINE = lamelle.Engine(tile_cache="256MiB")
    return _LAMELLE_ENGINE


def _shift_rgba(a, dx, dy, w, h):
    """(h, w) RGBA sampled from `a` ((h + 1, w + 1) RGBA) at (dx, dy) pixels in (0 <= d < 1), bilinear, as
    OpenSlide does at a fractional position. Opaque pixels are shifted as they are; see-through ones
    (unscanned edges) premultiplied first, so the clear glass doesn't darken the tissue next to it."""
    import cv2
    import numpy as np
    m = np.float32([[1, 0, dx], [0, 1, dy]])               # output pixel (x, y) from input (x + dx, y + dy)
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    if int(a[..., 3].min()) == 255:
        return cv2.warpAffine(a, m, (w, h), flags=flags, borderMode=cv2.BORDER_REPLICATE)
    alpha = a[..., 3:4]
    pre = np.concatenate([cv2.multiply(a[..., :3], np.repeat(alpha, 3, 2), scale=1 / 255), alpha], 2)
    out = cv2.warpAffine(pre, m, (w, h), flags=flags, borderMode=cv2.BORDER_REPLICATE)
    al = np.repeat(out[..., 3:4], 3, 2)
    rgb = cv2.divide(out[..., :3], al, scale=255)          # (0 where nothing is left: clear)
    return np.concatenate([rgb, out[..., 3:4]], 2)


class _LamelleSlide:
    """A slide read by lamelle (Rust, MIT / Apache-2.0: github.com/AzAvalon/lamelle), behind the OpenSlide API.

    Used for MRXS and the other formats DIVA has no reader of its own for (Leica SCN, Philips TIFF, generic
    tiled TIFF, Ventana BIF, VMS / VMU, Olympus VSI, Zeiss CZI, Philips iSyntax, KFBio KFB, ...). A whole read
    runs in Rust without the GIL, so DIVA's tile threads read side by side: MRXS on the development laptop
    939 tiles/s on one thread and 2,639 on eight, against OpenSlide's 318 and 564, with the same pixels.
    Levels, OpenSlide's property names, the label / macro photos and the color profile come from lamelle
    too. OpenSlide stays the fallback for a file lamelle can't open."""

    def __init__(self, path):
        self.s = _lamelle_engine().open(str(path))
        lv = self.s.levels
        self.dimensions = tuple(self.s.dimensions)
        self.level_count = len(lv)
        self.level_dimensions = [(int(l.width), int(l.height)) for l in lv]
        self.level_downsamples = [float(l.downsample) for l in lv]
        self.properties = dict(self.s.properties)
        if openslide is not None and openslide.PROPERTY_NAME_VENDOR not in self.properties:
            v = self.s.info.vendor or self.s.info.flavor
            if v:
                self.properties[openslide.PROPERTY_NAME_VENDOR] = str(v)
        self._assoc = None
        self._regions = None             # Leica SCN: per level, [(level-0 rect, level rect)] of each region
        self.color_profile = None
        try:
            icc = self.s.icc_profile()
            if icc:
                from PIL import ImageCms
                import io
                self.color_profile = ImageCms.ImageCmsProfile(io.BytesIO(bytes(icc)))
        except Exception:
            pass

    @property
    def associated_images(self):
        """The label, macro (and other) photos as PIL images, read on first use."""
        if self._assoc is None:
            out = {}
            for name in self.s.associated or ():
                try:
                    out[name] = Image.fromarray(self.s.read_associated(name)[..., :3], "RGB")
                except Exception:
                    pass
            self._assoc = out
        return self._assoc

    def get_best_level_for_downsample(self, ds):
        best = 0
        for i, d in enumerate(self.level_downsamples):
            if d <= ds * 1.001:
                best = i
        return best

    def get_thumbnail(self, size):
        return Image.fromarray(self.s.thumbnail(int(size[0]), int(size[1]))[..., :3], "RGB")

    def read_bgrx(self, level, x0, y0, w, h, background=(255, 255, 255)):
        """A region of `level` (its pixels) as (w, h, BGRx array): lamelle writes BGRA, unscanned parts
        clear; those become the glass color (tilepaint, without the GIL)."""
        from .tilepaint import glass_under_clear
        a = self.s.read(level=level, location=(x0, y0), size=(w, h), pixel_format="bgra")
        return w, h, glass_under_clear(a, background)

    def _mirax_source(self, level):
        """For MRXS, the level to build a read of `level` from, or None (read it as it is). lamelle's MRXS levels
        from 16x down sit about 5 level-0 px off its finer ones on CMU-1-Saved-1_2.mrxs (8x and finer: within 0.3
        px, like OpenSlide's), which cost VALIS 2 µm there (3.1 against 1.2 µm): those reads come from the 8x
        level instead, area-averaged (VALIS's whole-slide working image: about 25 megapixels read, a second)."""
        ds = self.level_downsamples
        if not level or ds[level] <= 8.5 or str(self.properties.get("openslide.vendor")) != "mirax":
            return None
        return max(i for i, d in enumerate(ds) if d <= 8.5)

    def _level_xy(self, location, level, w, h):
        """Where the level-0 `location` is in `level`'s pixels, as a fraction. Leica SCN keeps each scanned
        region as its own image, which lamelle puts on a whole pixel of the coarser level (rounded down, OpenSlide
        rounds to the nearest): the region's own pixels are exact, so a read is placed by the region it overlaps
        most (up to a level pixel better than OpenSlide: 11 level-0 px at 16x on Leica-1.scn)."""
        ds = self.level_downsamples[level]
        X, Y = float(location[0]), float(location[1])
        if level and self._regions is not False and self.properties.get("openslide.vendor") == "leica":
            try:
                if self._regions is None:
                    self._regions = {}
                pairs = self._regions.get(level)
                if pairs is None:
                    r0, rk = self.s.data_regions(0), self.s.data_regions(level)
                    pairs = list(zip(r0, rk)) if len(r0) == len(rk) else []
                    self._regions[level] = pairs
                best, area = None, 0.0
                for (a, b) in pairs:
                    ox = min(X + w * ds, a[0] + a[2]) - max(X, a[0])
                    oy = min(Y + h * ds, a[1] + a[3]) - max(Y, a[1])
                    if ox > 0 and oy > 0 and ox * oy > area:
                        best, area = (a, b), ox * oy
                if best is not None:
                    (x0, y0, w0, h0), (xk, yk, wk, hk) = best
                    return xk + (X - x0) * wk / w0, yk + (Y - y0) * hk / h0
            except Exception:                                # (no region list: the level's own grid)
                self._regions = False
        return X / ds, Y / ds

    def read_region(self, location, level, size):
        """Same as OpenSlide: `location` in level-0 pixels, `size` in pixels of `level`; RGBA, unscanned
        parts clear. A location between two pixels of a coarser level is resampled there, as OpenSlide does:
        lamelle's own level-0 reads truncate it to a whole level pixel (up to one level pixel off: 15 level-0
        px at 16x), which put VALIS's working images of an .mrxs a few µm off its full resolution."""
        w, h = int(size[0]), int(size[1])
        src = self._mirax_source(level)
        if src is not None:                                 # MRXS 16x and coarser: from the 8x level
            import cv2
            import numpy as np
            f = self.level_downsamples[level] / self.level_downsamples[src]
            a = np.asarray(self.read_region(location, src, (int(math.ceil(w * f)), int(math.ceil(h * f)))))
            if int(a[..., 3].min()) == 255:
                return Image.fromarray(cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA), "RGBA")
            alpha = a[..., 3:4]
            pre = np.concatenate([cv2.multiply(a[..., :3], np.repeat(alpha, 3, 2), scale=1 / 255), alpha], 2)
            out = cv2.resize(pre, (w, h), interpolation=cv2.INTER_AREA)
            rgb = cv2.divide(out[..., :3], np.repeat(out[..., 3:4], 3, 2), scale=255)
            return Image.fromarray(np.concatenate([rgb, out[..., 3:4]], 2), "RGBA")
        fx, fy = self._level_xy(location, level, w, h)
        x0, y0 = math.floor(fx + 1e-6), math.floor(fy + 1e-6)
        dx, dy = max(0.0, fx - x0), max(0.0, fy - y0)
        if dx < 1e-6 and dy < 1e-6:                         # on a level pixel (always so at level 0)
            return Image.fromarray(self.s.read(level=level, location=(x0, y0), size=(w, h), pixel_format="rgba"), "RGBA")
        a = self.s.read(level=level, location=(x0, y0), size=(w + 1, h + 1), pixel_format="rgba")
        return Image.fromarray(_shift_rgba(a, dx, dy, w, h), "RGBA")


class RealSlide:
    """A whole-slide image: a file, or a folder of DICOM files. Metadata is read when it is first opened."""
    is_real = True

    def __init__(self, path):
        path = Path(path)
        if path.is_file() and path.suffix.lower() == ".dcm":      # one file of a DICOM slide: use its folder
            path = path.parent
        self.path = path
        self.is_dicom = path.is_dir()
        self.format = ("DICOM" if self.is_dicom else "OME-TIFF" if _is_ome(path)
                       else FORMAT_BY_EXT.get(path.suffix.lower(), path.suffix.lstrip(".").upper()))
        self.name = path.name
        # its entry in the slide library (library.py), when it has one
        self.lib_id = self.lib_folder = self.copy_of = self.trashed = None
        self.anno_key = None             # its annotations' key in the database (None: the file's own)
        self.lib_added = 0.0
        self.stain = "DICOM WSI" if self.is_dicom else "OME-TIFF" if self.format == "OME-TIFF" else "Slide"
        self.seed = sum(map(ord, self.name)) % 997
        self.error = None
        self.reader = None               # "OpenSlide 4.0.1" or "TiffSlide 4.0.0", for the analysis record
        self.file_stat = None            # (bytes, time changed) when it was opened, for the analysis record
        self._osr = None
        self._direct = None              # _DirectTiles / _DirectDicom: tiles read without OpenSlide, if possible
        self._lock = threading.Lock()
        self.thumb_image = None          # QImage, about 1024 px on the long side
        self.icc_profile = None          # the slide's embedded color profile (Pillow ImageCmsProfile), if any
        self.icc_name = ""
        self.user_profile = None         # a profile file the user loaded instead (overrides the embedded one)
        self._icc_xform = None
        self._icc_key = None
        self._thumb_icc_pm = None
        self.label_image = None          # QImage of the slide label, if the file has one
        self._thumb_pm = self._list_pm = None
        # filled in by open()
        self.width = self.height = 1
        self.mpp = None
        self.base_mag = 20.0
        self.recorded_mag = None
        self.mag_source = "default"      # where base_mag came from (see _set_magnification)
        self.bounds = None
        self.background = "#ffffff"
        self.level_count = 1
        self.downsamples = [1.0]
        self.level_dims = [(1, 1)]
        self.level_src = [(0, 1)]        # per level: (the file's level it comes from, 1 = as stored / 2 = half size)

    def relink(self, path, name):
        """Read this slide from `path` from now on (its file was moved), as the same entry in the library."""
        keep = {k: getattr(self, k) for k in ("lib_id", "lib_folder", "copy_of", "trashed", "anno_key", "lib_added")}
        self.__init__(path)
        for k, v in keep.items():
            setattr(self, k, v)
        self.name = name
        for prewarm in (False, True):                       # its thumbnail may have been asked for and not found
            THUMBS.jobs.pop((id(self), prewarm), None)

    # ---- file access (thread-safe) ----------------------------------------
    def _open_target(self):
        if self.is_dicom:
            files = _dicom_files(self.path)
            if not files:
                raise FileNotFoundError("no .dcm files in the folder")
            return str(files[0])         # OpenSlide finds the rest of the series in the same folder
        return str(self.path)

    def open(self):
        with self._lock:
            if self._osr is None and self.error is None:
                try:
                    self._osr, mod = self._open_with_backend()
                    st = self.path.stat()
                    self.file_stat = st.st_size, st.st_mtime
                    self._read_metadata(mod)
                    self.level_src = [(i, 1) for i in range(self.level_count)]
                    self._direct = self._direct_reader()
                    if self.is_dicom and self.recorded_mag is None:     # OpenSlide doesn't pass it on for all
                        obj = self._dicom_objective()
                        if obj is not None:
                            self._set_magnification(obj)
                    self._add_half_levels()
                except Exception as e:      # unsupported or damaged file
                    self.error = f"{type(e).__name__}: {e}"
            return self._osr

    def _open_with_backend(self):
        """Pick a reader by format, trying the next one if a reader can't open the file:
        OME-TIFF: tifffile, then TiffSlide. DICOM: OpenSlide (metadata; tiles: _DirectDicom), then wsidicom.
        SVS, NDPI: OpenSlide (metadata; tiles: DIVA's own readers). Everything else (MRXS, SCN, Philips and
        plain TIFF, BIF, VMS, VSI, CZI, iSyntax, KFB, ...): lamelle, then OpenSlide (then TiffSlide for TIFF)."""
        target = self._open_target()
        if self.format == "OME-TIFF":
            order = ["tifffile", "tiffslide"]
        elif self.is_dicom:
            order = ["openslide", "wsidicom"]
        elif self.format in OWN_READERS:
            order = ["openslide"]
        elif self.path.suffix.lower() in (".tif", ".tiff"):
            order = ["lamelle", "openslide", "tiffslide"]
        else:
            order = ["lamelle", "openslide"]          # TiffSlide would misread vendor formats
        errors = []
        for name in order:
            try:
                if name == "lamelle":
                    if lamelle is None or openslide is None:          # (OpenSlide's property names are used)
                        continue
                    handle, mod = _LamelleSlide(target), openslide
                    self.reader = f"lamelle {lamelle.__version__}"
                elif name == "openslide":
                    handle, mod = openslide.OpenSlide(target), openslide
                    self.reader = f"OpenSlide {openslide.__library_version__}"
                    try:
                        handle.set_cache(_openslide_cache())
                    except Exception:                    # OpenSlide older than 4.0: keeps its own cache
                        pass
                elif name == "tiffslide" and tiffslide is not None:
                    handle, mod = tiffslide.TiffSlide(target), tiffslide
                    self.reader = f"TiffSlide {tiffslide.__version__}"
                elif name == "wsidicom" and wsidicom is not None:
                    handle, mod = _WsiDicomSlide(str(self.path)), openslide   # adapters use OpenSlide's property names
                    self.reader = f"wsidicom {wsidicom.__version__}"
                elif name == "tifffile":
                    import tifffile
                    handle, mod = _OmeTiffSlide(target), openslide
                    self.reader = f"tifffile {tifffile.__version__}"
                else:
                    continue
                return handle, mod
            except Exception as e:
                errors.append(f"{type(e).__name__}: {e}")
        raise RuntimeError(errors[0] if errors else "no slide reader installed")

    def _read_metadata(self, mod):
        osr, props = self._osr, self._osr.properties
        self.width, self.height = osr.dimensions
        self.level_count = osr.level_count
        self.downsamples = [float(d) for d in osr.level_downsamples]
        self.level_dims = [tuple(map(int, d)) for d in osr.level_dimensions]
        mx, my = _num(props, mod.PROPERTY_NAME_MPP_X), _num(props, mod.PROPERTY_NAME_MPP_Y)
        self.mpp = (mx + my) / 2 if mx and my else (mx or my)
        if self.mpp is not None and not 0.05 <= self.mpp <= 50:   # e.g. a TIFF without a real resolution
            self.mpp = None
        # across and down, for distances (mpp is their mean)
        self.mpp_xy = (mx or my, my or mx) if self.mpp else None
        self._set_magnification(_num(props, mod.PROPERTY_NAME_OBJECTIVE_POWER))   # DICOM: see open()
        b = [_num(props, k) for k in (mod.PROPERTY_NAME_BOUNDS_X, mod.PROPERTY_NAME_BOUNDS_Y,
                                      mod.PROPERTY_NAME_BOUNDS_WIDTH, mod.PROPERTY_NAME_BOUNDS_HEIGHT)]
        self.bounds = tuple(int(v) for v in b) if all(v is not None for v in b) and b[2] and b[3] else None
        bg = props.get(mod.PROPERTY_NAME_BACKGROUND_COLOR)
        self.background = "#" + bg if bg else "#ffffff"
        vendor = str(props.get(mod.PROPERTY_NAME_VENDOR) or "")
        try:
            self.icc_profile = getattr(osr, "color_profile", None)
        except Exception:
            self.icc_profile = None
        if self.icc_profile is not None:
            try:
                from PIL import ImageCms
                self.icc_name = ImageCms.getProfileDescription(self.icc_profile).strip()
            except Exception:
                self.icc_name = "embedded profile"
        if self.format == "OME-TIFF":
            self.stain = "OME-TIFF"
        elif self.is_dicom:
            self.stain = "DICOM WSI"
        else:
            self.stain = VENDOR_NAMES.get(vendor, vendor.title() or self.stain)

    MAG_MISMATCH = 1.5        # recorded magnification vs pixel size: further apart than this, trust the pixels

    def _set_magnification(self, recorded):
        """The magnification of the slide's full-resolution pixels (what DIVA's zoom readout and presets
        are relative to), and where it came from (`mag_source`: "file", "pixel size", "file, resampled"
        or "default").

        - The file says (Aperio AppMag, OME objective, DICOM ObjectiveLensPower, ...): use it, unless the
          pixel size disagrees by more than MAG_MISMATCH: a resampled image (Leica-4 is a 40x scan
          shrunk 4x), whose pixels are what count on screen.
        - The file doesn't say: 10 µm divided by the pixel size, the convention scanner makers use
          (0.25 µm/px is "40x", 0.121 µm/px is 3DHISTECH's "82x"), rounded to a whole number; not
          snapped to a standard objective.
        - Neither: 20x."""
        est = 10 / self.mpp if self.mpp else None
        self.recorded_mag = recorded if recorded is not None and 1 <= recorded <= 200 else None
        if self.recorded_mag is not None and (est is None or max(est, self.recorded_mag) /
                                              min(est, self.recorded_mag) <= self.MAG_MISMATCH):
            self.base_mag, self.mag_source = float(self.recorded_mag), "file"
        elif est is not None:
            self.base_mag = float(max(1, round(est)))
            self.mag_source = "file, resampled" if self.recorded_mag is not None else "pixel size"
        else:
            self.base_mag, self.mag_source = 20.0, "default"

    def _dicom_objective(self):
        """ObjectiveLensPower from the slide's DICOM optical path (through wsidicom, which the DICOM
        reader has open already), or None."""
        w = getattr(self._direct, "w", None) or getattr(self._osr, "w", None)
        try:
            for op in (w.metadata.pyramid.optical_paths if w is not None else []):
                power = getattr(getattr(op, "objective", None), "objective_power", None)
                if power:
                    return float(power)
        except Exception:
            pass
        return None

    def magnification_text(self):
        """For the bottom row: "40×" when the file records the magnification; "" when it doesn't (the
        pixel size, listed beside it, says it all); for a resampled image, what it was scanned at."""
        if self.mag_source == "file":
            return f"{self.base_mag:g}×"
        if self.mag_source == "file, resampled":
            return f"resampled from a {self.recorded_mag:g}× scan"
        return ""

    def _direct_reader(self):
        """A faster tile reader beside OpenSlide, for formats DIVA can decode itself (see _DirectTiles):
        Aperio SVS. OpenSlide still provides the metadata, thumbnail, label and color profile, and
        reads any level the direct reader can't. DICOM: the stored frames through wsidicom (_DirectDicom).
        None when it doesn't apply."""
        if self.is_dicom and wsidicom is not None:
            try:
                w = self._osr.w if isinstance(self._osr, _WsiDicomSlide) else wsidicom.WsiDicom.open(str(self.path))
                reader = _DirectDicom(w, self.level_dims)
                return reader if any(reader.layouts) else None
            except Exception:
                return None
        if openslide is None or not isinstance(self._osr, openslide.OpenSlide):
            return None
        if self.format == "NDPI":
            try:
                reader = _DirectNdpi(self.path, self.level_dims)
                return reader if any(reader.layouts) else None
            except Exception:
                return None
        if self.format != "SVS":
            return None
        try:
            import tifffile
            tf = tifffile.TiffFile(str(self.path))
            if not tf.is_svs:
                return None
            pages = []
            for lw, lh in self.level_dims:          # each OpenSlide level is the tiled page of the same size
                pages.append(next((pg for pg in tf.pages if pg.is_tiled and
                                   (int(pg.imagewidth), int(pg.imagelength)) == (lw, lh)), None))
            reader = _DirectTiles(self.path, pages)
            reader._tf = tf                         # keep the file's page objects alive
            return reader if any(reader.layouts) else None
        except Exception:
            return None

    def content_rect(self):
        """The scanned area in level-0 pixels (the whole image when the file doesn't say)."""
        return self.bounds or (0, 0, self.width, self.height)

    HALF_GAP = 3.5           # add a half-size level where the next stored level is this many times smaller

    def _add_half_levels(self):
        """In-between levels for JPEG 2000 slides whose pyramid jumps 4x (most Aperio JPEG 2000 SVS).

        Where the next stored level is 4x smaller, a view zoomed just short of it needs about 16x the
        screen's pixels decoded from the finer level, 670 stored tiles to fill a 1440p screen. JPEG 2000
        can decode a tile at half resolution directly, from its own wavelet levels, 3.7x faster than at
        full size (0.9 ms against 3.3 ms per 256 px tile on the development laptop). So a level at
        twice the downsample is added, decoded that way: at the worst zoom about a third of the work.

        Its pixels are JPEG 2000's own half-size image (a sharp low-pass, as the stored coarser levels
        are made), not the stored level shrunk by averaging pixels: at most a quarter of one of its
        pixels apart from that, and slightly crisper. The stored levels keep their indexes in
        `level_src`; nothing is written to the file. Only for levels the direct readers decode."""
        d = self._direct
        stored_ds, stored_dims = list(self.downsamples), list(self.level_dims)
        src, ds, dims = [], [], []
        for i in range(len(stored_ds)):
            src.append((i, 1))
            ds.append(stored_ds[i])
            dims.append(stored_dims[i])
            nxt = stored_ds[i + 1] / stored_ds[i] if i + 1 < len(stored_ds) else 0
            lay = d.layouts[i] if d is not None and d.can(i) else None
            if (nxt >= self.HALF_GAP and lay is not None and lay.get("j2k") and lay["tw"] % 2 == 0
                    and lay["th"] % 2 == 0 and hasattr(d, "read_half")):
                lw, lh = stored_dims[i]
                src.append((i, 2))
                ds.append(stored_ds[i] * 2)
                dims.append(((lw + 1) // 2, (lh + 1) // 2))
        self.level_src, self.downsamples, self.level_dims, self.level_count = src, ds, dims, len(ds)

    def level_for(self, downsample):
        """Level to read from when one screen pixel covers `downsample` level-0 pixels: the coarsest
        one that is still at least as sharp as the screen (as OpenSlide picks)."""
        want = max(1.0, downsample)
        best = 0
        for i, d in enumerate(self.downsamples):
            if d <= want * 1.0001:
                best = i
        return best

    # ---- color management ---------------------------------------------------
    def profile(self):
        """The profile in use: one the user loaded, else the embedded one, else None."""
        return self.user_profile or self.icc_profile

    def has_icc(self):
        return self.profile() is not None

    def icc_transform(self):
        """Profile -> sRGB transform, built once per profile (LittleCMS, through Pillow)."""
        prof = self.profile()
        if prof is None:
            return None
        if self._icc_key is not prof:
            from PIL import ImageCms
            with self._lock:
                if self._icc_key is not prof:
                    try:
                        intent = ImageCms.getDefaultIntent(prof)
                    except Exception:
                        intent = ImageCms.Intent.PERCEPTUAL
                    self._icc_xform = ImageCms.buildTransform(prof, ImageCms.createProfile("sRGB"), "RGB", "RGB",
                                                              renderingIntent=intent)
                    self._icc_key = prof
        return self._icc_xform

    def set_user_profile(self, path):
        """Use a profile file instead of the embedded one (None goes back to the embedded one)."""
        from PIL import ImageCms
        self.user_profile = ImageCms.getOpenProfile(str(path)) if path else None
        self._thumb_icc_pm = None

    def _apply_icc(self, pil_rgb):
        xf = self.icc_transform()
        if xf is None:
            return pil_rgb
        from PIL import ImageCms
        return ImageCms.applyTransform(pil_rgb, xf)

    def read_tile(self, level, col, row, icc=False):
        """One tile as a QImage (the desktop viewer's format). Safe to call from a worker thread."""
        return _qimage_bgrx(self.read_tile_bgrx(level, col, row, icc))

    def read_tile_bgrx(self, level, col, row, icc=False):
        """Decode one tile as (width, height, BGRx pixels: bytes, or an (h, w, 4) uint8 array from DIVA's own
        readers). No interface code: a web tile server can
        call this too. Safe from any thread.

        `icc` is for display only (the viewer's ICC toggle): training, analysis and export always read
        the raw pixels (icc=False), and the slide file is never changed."""
        self.open()
        lw, lh = self.level_dims[level]
        x, y = col * TILE, row * TILE
        w, h = min(TILE, lw - x), min(TILE, lh - y)
        stored, factor = self.level_src[level]
        if factor == 1:
            return self._read_stored(stored, x, y, w, h, icc)
        # a half-size level (see _add_half_levels): its region of the stored level, decoded at half size
        bg = QColor(self.background)
        glass = (bg.red(), bg.green(), bg.blue())
        sw, sh = self._stored_dims(stored)
        rx, ry = 2 * x, 2 * y
        rw, rh = min(2 * w, sw - rx), min(2 * h, sh - ry)
        try:
            data = self._direct.read_half(stored, rx, ry, rw, rh, glass)
            hw, hh = (rw + 1) // 2, (rh + 1) // 2
            if (hw, hh) != (w, h):                          # an odd edge: pad or trim to the level's size
                data = _resize_bgrx(data, hw, hh, w, h, glass)
        except Exception:                                  # can't decode at half size: full size, then averaged
            fw, fh, full = self._read_stored(stored, rx, ry, rw, rh, False)
            data = _shrink_bgrx(full, fw, fh, w, h)
        if icc and self.has_icc():
            rgb = Image.frombuffer("RGB", (w, h), data, "raw", "BGRX", 0, 1)
            return _bgrx(self._apply_icc(rgb))
        return w, h, data

    def _stored_dims(self, stored):
        for (i, f), dims in zip(self.level_src, self.level_dims):
            if i == stored and f == 1:
                return dims
        raise IndexError(stored)

    def _stored_ds(self, stored):
        for (i, f), ds in zip(self.level_src, self.downsamples):
            if i == stored and f == 1:
                return ds
        raise IndexError(stored)

    def _read_stored(self, level, x, y, w, h, icc=False):
        """A region of one of the file's own levels (in its pixels) as (w, h, BGRx bytes)."""
        osr = self.open()
        ds = self._stored_ds(level)
        direct = self._direct
        if direct is not None and direct.can(level):
            try:
                bg = QColor(self.background)
                data = direct.read(level, x, y, w, h, (bg.red(), bg.green(), bg.blue()))
                if icc and self.has_icc():
                    rgb = Image.frombuffer("RGB", (w, h), data, "raw", "BGRX", 0, 1)
                    return _bgrx(self._apply_icc(rgb))
                return w, h, data
            except Exception:                              # a tile it can't decode: OpenSlide below
                pass
        if isinstance(osr, openslide.OpenSlide):
            fast = self._read_tile_openslide(osr, int(x * ds), int(y * ds), level, w, h, icc)
            if fast is not None:
                return fast
        elif hasattr(osr, "read_bgrx"):                    # OME-TIFF read directly (see _OmeTiffSlide)
            bg = QColor(self.background)
            fast = osr.read_bgrx(level, x, y, w, h, (bg.red(), bg.green(), bg.blue()))
            if fast is not None:
                if icc and self.has_icc():
                    rgb = Image.frombuffer("RGB", (w, h), fast[2], "raw", "BGRX", 0, 1)
                    return _bgrx(self._apply_icc(rgb))
                return fast
        region = osr.read_region((int(x * ds), int(y * ds)), level, (w, h))
        if region.mode == "RGBA":                          # OpenSlide: empty areas are transparent
            bg = Image.new("RGB", (w, h), self.background)
            bg.paste(region, mask=region.getchannel("A"))
            region = bg
        if icc:
            region = self._apply_icc(region.convert("RGB") if region.mode != "RGB" else region)
        return _bgrx(region)

    def _read_tile_openslide(self, osr, x0, y0, level, w, h, icc):
        """OpenSlide's own pixels, passed on as they are.

        OpenSlide writes premultiplied 32-bit ARGB, which is exactly Qt's native format, so an opaque
        tile needs no conversion at all; the read itself runs without Python's GIL (ctypes releases
        it), which keeps the interface thread responsive while tiles decode. Tiles with see-through
        edges are composited onto the glass color with numpy. None: use the regular path."""
        try:
            import ctypes
            import numpy as np
            from openslide import lowlevel
            buf = (w * h * ctypes.c_uint32)()
            lowlevel._read_region(osr._osr, buf, x0, y0, level, w, h)
        except Exception:
            return None
        arr = np.frombuffer(buf, dtype=np.uint32)
        if int(arr.min()) < 0xFF000000:                   # some pixels not fully opaque: composite onto glass
            hx = self.background.lstrip("#")
            bg_r, bg_g, bg_b = int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)
            if int(arr.max()) == 0 and not icc:           # nothing scanned here: plain glass
                glass_px = np.uint32(0xFF000000 | (bg_r << 16) | (bg_g << 8) | bg_b)
                return w, h, np.full(w * h, glass_px, dtype=np.uint32).tobytes()
            px = arr.view(np.uint8).reshape(-1, 4).astype(np.uint16)          # B, G, R, A
            inv = 255 - px[:, 3:4]
            glass = np.array([bg_b, bg_g, bg_r], dtype=np.uint16)
            out = np.empty((w * h, 4), dtype=np.uint8)
            out[:, :3] = np.minimum(px[:, :3] + (glass * inv + 128) // 255, 255)  # premultiplied "over"
            out[:, 3] = 255
            buf = out.tobytes()
        if icc and self.has_icc():
            rgb = Image.frombuffer("RGB", (w, h), bytes(buf), "raw", "BGRX", 0, 1)
            return _bgrx(self._apply_icc(rgb))
        return w, h, bytes(buf)

    _previews_full = False

    def load_previews(self, full=True):
        """Thumbnail and label image. Safe to call from a worker thread.

        The slide list needs only the thumbnail (full=False): it comes from DIVA's thumbnail cache when the
        file hasn't changed since (no need to open the slide), else from the file, and is then cached. The
        viewer needs everything (full=True): the slide is opened for its label and color profile."""
        if self.error:
            return
        if self.thumb_image is None:
            cached = thumb_cache_get(self)
            if cached is not None:
                img, meta = cached
                self.thumb_image = img
                if self._osr is None:                  # size and scanner for the list until the file is opened
                    self.width, self.height = meta.get("width", self.width), meta.get("height", self.height)
                    self.stain = meta.get("stain", self.stain)
        if self._previews_full or (not full and self.thumb_image is not None):
            return
        osr = self.open()
        if osr is None:
            return
        thumb = None
        if self.thumb_image is None:
            thumb = osr.get_thumbnail((1024, 1024))
            if thumb.mode != "RGB":
                thumb = thumb.convert("RGB")
            self.thumb_image = _to_qimage(thumb)
            thumb_cache_put(self)
        if self.has_icc():                     # the corrected thumbnail too, and the transform warmed up
            try:
                if thumb is None:
                    img = self.thumb_image.convertToFormat(QImage.Format_RGB888)
                    thumb = Image.frombuffer("RGB", (img.width(), img.height()), bytes(img.constBits()), "raw",
                                             "RGB", img.bytesPerLine(), 1).copy()
                self.thumb_icc_image = _to_qimage(self._apply_icc(thumb))
            except Exception:
                self.thumb_icc_image = None
        lab = osr.associated_images.get("label")
        if lab is None:
            lab = osr.associated_images.get("macro")      # no separate label: the slide photo shows it
        if lab is not None:
            if lab.mode == "RGBA":
                bg = Image.new("RGB", lab.size, "#ffffff")
                bg.paste(lab, mask=lab.getchannel("A"))
                lab = bg
            self.label_image = _to_qimage(lab)
        self._previews_full = True

    # ---- previews for the UI (main thread) --------------------------------
    def thumb_pixmap(self, icc=False):
        """The whole slide at about 1024 px: overview, and what shows while sharper tiles load."""
        if self._thumb_pm is None:
            self.load_previews()
            self._thumb_pm = QPixmap.fromImage(self.thumb_image) if self.thumb_image is not None else QPixmap()
        if not (icc and self.has_icc()) or self._thumb_pm.isNull():
            return self._thumb_pm
        if self._thumb_icc_pm is None and getattr(self, "thumb_icc_image", None) is not None and self.user_profile is None:
            self._thumb_icc_pm = QPixmap.fromImage(self.thumb_icc_image)
        if self._thumb_icc_pm is None:
            img = self.thumb_image.convertToFormat(QImage.Format_RGB888)
            pil = Image.frombuffer("RGB", (img.width(), img.height()), bytes(img.constBits()), "raw", "RGB",
                                   img.bytesPerLine(), 1)
            self._thumb_icc_pm = QPixmap.fromImage(_to_qimage(self._apply_icc(pil)))
        return self._thumb_icc_pm

    def prewarm(self):
        """Background work after opening: decode slow coarse levels ahead (OME-TIFF strip levels)."""
        osr = self.open()
        if osr is not None and hasattr(osr, "prewarm"):
            osr.prewarm()

    def list_thumb(self, w=128, h=90):
        """Small preview for the slide list; a plain placeholder until the thumbnail has loaded."""
        if self._list_pm is not None:
            return self._list_pm
        from . import theme
        scale = 2
        pm = QPixmap(w * scale, h * scale)
        pm.fill(QColor(theme.BG_RAISED) if not self.error else QColor(theme.ERROR_SOFT))
        if self.thumb_image is None:
            if not self.error:
                THUMBS.request(self)                       # the cached thumbnail, or one from the file
            pm.setDevicePixelRatio(scale)
            return pm
        img = self.thumb_image.scaled(w * scale, h * scale, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        p = QPainter(pm)
        p.fillRect(pm.rect(), QColor(self.background))
        p.drawImage((pm.width() - img.width()) // 2, (pm.height() - img.height()) // 2, img)
        p.end()
        pm.setDevicePixelRatio(scale)
        self._list_pm = pm
        return pm


# ---------------------------------------------------------------- background loading
def _wait_pool(pool, ms, done=lambda: True):
    """Wait for a thread pool without holding Python's GIL.

    QThreadPool.waitForDone (and QTest.qWait) keep the GIL while they block, so workers that
    need it to finish (to hand back a tile) would stall; poll with time.sleep instead, which
    releases it, and process events so finished tiles are delivered."""
    import time
    from PySide6.QtCore import QCoreApplication
    end = time.perf_counter() + ms / 1000
    while time.perf_counter() < end:
        QCoreApplication.processEvents()
        if pool.activeThreadCount() == 0 and done():
            QCoreApplication.processEvents()
            return True
        time.sleep(0.003)
    return False


def shutdown():
    """Stop background loading (connected to the app quitting)."""
    for lazy in (TILES, THUMBS):
        if lazy.obj is not None:
            lazy.obj.shutdown()


class _Job(QRunnable):
    def __init__(self, fn):
        super().__init__()
        self.setAutoDelete(False)        # Python keeps the reference, so a queued job can be taken back
        self.fn = fn

    def run(self):
        self.fn()


# Tile request priorities: higher runs first.
COVER, VISIBLE, NEIGHBOUR, FINER = 3, 2, 1, 0


def _cache_bytes():
    """Decoded-tile cache size: about an eighth of the computer's memory, 512 MB to 2 GB."""
    total = None
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            total = st.ullTotalPhys
    except Exception:
        pass
    if total is None:
        try:
            import os
            total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        except Exception:
            total = 8 * 1024 ** 3
    return int(min(2 * 1024 ** 3, max(512 * 1024 ** 2, total // 8)))


class TileLoader(QObject):
    """Decodes tiles on worker threads and keeps the most recent ones in memory.

    Requests carry a priority (COVER > VISIBLE > NEIGHBOR > FINER), so the few coarse tiles that
    cover the view come first, then what is on screen, then prefetching. A request for a tile that
    is already queued at a lower priority moves it up."""
    _arrived = Signal()                      # finished tiles are waiting (emitted by a worker, once per batch)
    updated = Signal()                       # new tiles are in the cache (main thread, coalesced)

    def __init__(self, threads=None):
        super().__init__()
        import collections
        import os
        # Workers put finished tiles here and wake the main thread once per batch, not once per tile:
        # every wake-up has to win Python's GIL back from busy workers, and one per tile stalls frames.
        self._done = collections.deque()
        self._done_lock = threading.Lock()
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(threads or max(4, min(8, (os.cpu_count() or 4) - 2)))
        self.cache = OrderedDict()           # key -> QPixmap, least recently used first
        self.bytes = 0
        self.cap = CACHE_BYTES or _cache_bytes()
        self.born = {}                       # key -> time it arrived (for the fade-in)
        self.pending = {}                    # key -> queued or running job
        self.failed = set()
        self.gen = 0                         # bumps whenever the cache changes (a frame drawn earlier is stale)
        self.pinned = {}                     # slide id -> keys never evicted (coarse levels of open slides)
        self._arrived.connect(self._drain)
        self._notify = QTimer(self, singleShot=True, interval=0, timeout=self.updated.emit)

    def _deliver(self, key, img):
        """Called on a worker: queue the result, waking the main thread only if the queue was empty."""
        with self._done_lock:
            wake = not self._done
            self._done.append((key, img))
        if wake:
            try:
                self._arrived.emit()
            except RuntimeError:          # the app is closing and the loader is gone
                pass

    def _drain(self):
        """Main thread: store every tile that has arrived since the last wake-up."""
        while True:
            with self._done_lock:
                if not self._done:
                    return
                batch = list(self._done)
                self._done.clear()
            for key, img in batch:
                self._store(key, img)

    @staticmethod
    def key(slide, level, col, row, icc=False):
        return (id(slide), level, col, row, icc)

    def get(self, key):
        pm = self.cache.get(key)
        if pm is not None:
            self.cache.move_to_end(key)
        return pm

    def request(self, slide, level, col, row, priority=VISIBLE, icc=False):
        key = self.key(slide, level, col, row, icc)
        if key in self.cache or key in self.failed:
            return
        job = self.pending.get(key)
        if job is not None:
            if priority > job.priority and self.pool.tryTake(job):   # still queued: move it up
                job.priority = priority
                self.pool.start(job, priority)
            return

        def work():
            try:
                img = slide.read_tile(level, col, row, icc)
            except Exception:
                img = None
            self._deliver(key, img)

        job = _Job(work)
        job.priority = priority
        self.pending[key] = job
        self.pool.start(job, priority)

    def keep_only(self, wanted):
        """Drop queued jobs that are no longer wanted (the view moved on)."""
        for key in [k for k in self.pending if k not in wanted]:
            if self.pool.tryTake(self.pending[key]):
                del self.pending[key]

    def _store(self, key, img):
        self.pending.pop(key, None)
        if img is None:
            self.failed.add(key)
            return
        import time
        pm = img                                   # kept as a QImage: already in the native format, drawn as is
        old = self.cache.pop(key, None)
        if old is not None:
            self.bytes -= old.width() * old.height() * 4
        self.cache[key] = pm
        self.born[key] = time.perf_counter()
        self.bytes += pm.width() * pm.height() * 4
        self.gen += 1
        pinned = self._pinned_all()
        skipped = 0
        while self.bytes > self.cap and len(self.cache) > skipped + 1:
            k, gone = self.cache.popitem(last=False)
            if k in pinned:                          # coarse levels of open slides stay
                self.cache[k] = gone
                skipped += 1
                continue
            self.born.pop(k, None)
            self.bytes -= gone.width() * gone.height() * 4
        self._notify.start()

    # ---- coarse levels kept in memory -------------------------------------------------
    PIN_PIXELS = 8e6                 # per slide: the coarsest levels up to about this many pixels (~32 MB)

    def pin_levels(self, slide, icc=False):
        """Load the slide's coarsest levels and keep them: zooming out is then instant, and there is
        always something better than the thumbnail to show while sharper tiles load."""
        keys = self.pinned.setdefault(id(slide), set())
        total = 0
        for lv in range(slide.level_count - 1, -1, -1):
            w, h = slide.level_dims[lv]
            if total + w * h > self.PIN_PIXELS and total > 0:
                break
            total += w * h
            for row in range((h - 1) // TILE + 1):
                for col in range((w - 1) // TILE + 1):
                    keys.add(self.key(slide, lv, col, row, icc))
                    self.request(slide, lv, col, row, COVER, icc)

    def pinned_keys(self, slide):
        return self.pinned.get(id(slide), set())

    def unpin(self, slide):
        """The slide was closed: its coarse levels may be evicted again."""
        self.pinned.pop(id(slide), None)

    def _pinned_all(self):
        out = set()
        for keys in self.pinned.values():
            out |= keys
        return out

    def drop(self, slide, icc=None):
        """Forget one slide's tiles (only its color-corrected ones with icc=True)."""
        sid = id(slide)
        for k in [k for k in self.cache if k[0] == sid and (icc is None or k[4] == icc)]:
            pm = self.cache.pop(k)
            self.born.pop(k, None)
            self.bytes -= pm.width() * pm.height() * 4
        self.gen += 1
        self.keep_only({k for k in self.pending if k[0] != sid or (icc is not None and k[4] != icc)})

    def clear(self):
        """Empty the cache (drops queued reads too)."""
        self.keep_only(set())
        self.cache.clear()
        self.born.clear()
        self.bytes = 0
        self.failed.clear()
        self.gen += 1

    def wait(self, ms=30000):
        """Until queued tiles are decoded and stored (tests and screenshots)."""
        _wait_pool(self.pool, ms, lambda: not self.pending)
        self._drain()

    def shutdown(self):
        """Drop queued work and let running reads finish (on quit), so no worker outlives the app."""
        self.pool.clear()
        self.pending.clear()
        _wait_pool(self.pool, 3000)


# ---- thumbnail cache: Documents/DIVA/thumbs, one JPEG (and a few numbers) per slide file version ----
def _thumb_key(slide):
    """The cache name for a slide file as it is now: its path, size and modification time (a changed or
    replaced file gets a new thumbnail). A DICOM folder counts by its files."""
    import hashlib
    p = Path(slide.path)
    try:
        if p.is_dir():
            files = _dicom_files(p)
            sig = "|".join(f"{f.name}:{f.stat().st_size}:{f.stat().st_mtime_ns}" for f in files)
        else:
            st = p.stat()
            sig = f"{st.st_size}:{st.st_mtime_ns}"
    except OSError:
        return None
    return hashlib.sha1(f"{str(p.resolve()).lower()}|{sig}".encode("utf-8")).hexdigest()[:24]


def _thumb_dir():
    from .annotations import data_dir
    return data_dir() / "thumbs"


def thumb_cache_get(slide):
    """(QImage, {"width", "height", "stain"}) from the cache, or None."""
    import json
    key = _thumb_key(slide)
    if key is None:
        return None
    jpg = _thumb_dir() / f"{key}.jpg"
    meta = jpg.with_suffix(".json")
    if not (jpg.exists() and meta.exists()):
        return None
    img = QImage(str(jpg))
    if img.isNull():
        return None
    try:
        info = json.loads(meta.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        info = {}
    return img.convertToFormat(QImage.Format_RGB32), info


def thumb_cache_put(slide):
    """Keep the slide's thumbnail (about 100 KB), so the list doesn't open the slide next time."""
    import json
    key = _thumb_key(slide)
    if key is None or slide.thumb_image is None:
        return
    try:
        d = _thumb_dir()
        d.mkdir(parents=True, exist_ok=True)
        jpg = d / f"{key}.jpg"
        tmp = d / f"{key}.tmp.jpg"
        if slide.thumb_image.save(str(tmp), "JPG", 90):
            tmp.replace(jpg)
            jpg.with_suffix(".json").write_text(json.dumps({"width": slide.width, "height": slide.height,
                                                            "stain": slide.stain, "name": slide.name}),
                                                encoding="utf-8")
    except OSError:
        pass


class ThumbnailLoader(QObject):
    """Loads slide thumbnails in the background for the slide list."""
    _done = Signal(object)
    ready = Signal(object)                   # a slide's thumbnail is ready (main thread)

    def __init__(self):
        super().__init__()
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(2)
        self.jobs = {}
        self._done.connect(self._finish)

    def request(self, slide, prewarm=False):
        """The slide's thumbnail for the list (from the cache when it can); with `prewarm` (the viewer opened
        it), everything, and slow coarse levels decoded ahead."""
        key = (id(slide), bool(prewarm))
        if key in self.jobs:
            return

        def work():
            try:
                slide.load_previews(full=prewarm)
                if prewarm:
                    slide.prewarm()
            except Exception as e:
                slide.error = slide.error or f"{type(e).__name__}: {e}"
            try:
                self._done.emit(slide)
            except RuntimeError:          # the app is closing and the loader is gone: nothing to tell
                pass

        self.jobs[key] = _Job(work)
        self.pool.start(self.jobs[key])

    def _finish(self, slide):
        self.ready.emit(slide)

    def wait(self, ms=60000):
        _wait_pool(self.pool, ms)

    def shutdown(self):
        self.pool.clear()
        _wait_pool(self.pool, 3000)


class _Lazy:
    """Create the loaders on first use, after the QApplication exists."""

    def __init__(self, cls):
        self.cls, self.obj = cls, None

    def __getattr__(self, name):
        if self.obj is None:
            self.obj = self.cls()
        return getattr(self.obj, name)

    def __setattr__(self, name, value):          # assignments go to the loader, not this proxy
        if name in ("cls", "obj"):
            object.__setattr__(self, name, value)
            return
        if self.obj is None:
            self.obj = self.cls()
        setattr(self.obj, name, value)


TILES = _Lazy(TileLoader)
THUMBS = _Lazy(ThumbnailLoader)


def _slides_in(folder):
    """RealSlides in one folder: slide files, plus subfolders that hold a DICOM slide."""
    out = []
    for p in sorted(folder.iterdir(), key=lambda p: p.name.lower()):
        if p.is_file() and p.suffix.lower() in SLIDE_EXTENSIONS and p.suffix.lower() != ".dcm":
            out.append(RealSlide(p))
        elif p.is_dir() and _dicom_files(p):
            out.append(RealSlide(p))
    return out


def scan_folder(folder):
    """RealSlides for the slides directly in a folder (sorted by name)."""
    folder = Path(folder)
    if not available() or not folder.is_dir():
        return []
    return _slides_in(folder)


# Sample-slide subfolders, in the order they show in the database. The first three are DIVA's first formats.
SAMPLE_GROUPS = (("svs", "SVS"), ("dicom", "DICOM WSI"), ("ome-tiff", "OME-TIFF"), ("other-formats", "Other formats"))


def sample_database():
    """A database folder for data/sample-slides, with a subfolder per format; None when there are none."""
    if not available() or not SAMPLE_DIR.is_dir():
        return None
    children = []
    for sub, title in SAMPLE_GROUPS:
        slides = scan_folder(SAMPLE_DIR / sub)
        if slides:
            children.append({"name": title, "children": [], "slides": slides, "added": _made(SAMPLE_DIR / sub)})
    loose = scan_folder(SAMPLE_DIR)
    if not children and not loose:
        return None
    return {"name": "Sample slides", "children": children, "slides": loose, "added": _made(SAMPLE_DIR)}


def _made(path):
    """When a folder was made (its creation time on Windows), for sorting folders by date."""
    try:
        st = Path(path).stat()
        return getattr(st, "st_birthtime", None) or st.st_ctime
    except OSError:
        return 0.0


def is_slide_file(path):
    """True if OpenSlide, lamelle or TiffSlide recognizes the file (or the DICOM folder it belongs to)."""
    path = Path(path)
    if not available():
        return False
    if path.suffix.lower() == ".dcm" or path.is_dir():
        s = RealSlide(path)
        return s.open() is not None
    try:
        if openslide.OpenSlide.detect_format(str(path)) is not None:
            return True
    except Exception:
        pass
    if lamelle is not None:
        try:
            _lamelle_engine().open(str(path)).close()
            return True
        except Exception:
            pass
    if tiffslide is not None:
        try:
            return tiffslide.TiffSlide.detect_format(str(path)) is not None
        except Exception:
            return False
    return False
