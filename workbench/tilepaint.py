"""Painting decoded pixels into a BGRx tile without holding Python's GIL.

DIVA's own slide readers (slides.py) decode the stored tiles with imagecodecs, which lets go of the GIL, but the
work around the decoder (the glass fill, a NumPy copy per color channel, a copy to bytes) held it: 65 % of a
512 px SVS tile's time, so the tile threads queued for it (8 threads read only 1.3x what one did). Here that
work is a few small Numba functions compiled with nogil, and the glass is filled only where nothing was painted:
on the development laptop CMU-1.svs went from 571 to 1656 tiles a second on 8 threads, with the same pixels.

`Canvas` is what a reader uses: `put` each decoded piece (RGB, gray, or one color plane, any strides), then
`done(glass)` gives the (h, w, 4) uint8 BGRx array (alpha 255). Without Numba the same steps run in NumPy."""
import numpy as np

try:
    import numba
    _jit = numba.njit(nogil=True, cache=True)
except Exception:                      # Numba missing: the NumPy versions below
    numba = None


if numba is not None:
    @_jit
    def _paint_rgb(out, seg, oy, ox, sy, sx, h, w):
        for y in range(h):
            for x in range(w):
                out[oy + y, ox + x, 0] = seg[sy + y, sx + x, 2]
                out[oy + y, ox + x, 1] = seg[sy + y, sx + x, 1]
                out[oy + y, ox + x, 2] = seg[sy + y, sx + x, 0]
                out[oy + y, ox + x, 3] = 255

    @_jit
    def _paint_grey(out, seg, oy, ox, sy, sx, h, w):
        for y in range(h):
            for x in range(w):
                v = seg[sy + y, sx + x]
                out[oy + y, ox + x, 0] = v
                out[oy + y, ox + x, 1] = v
                out[oy + y, ox + x, 2] = v
                out[oy + y, ox + x, 3] = 255

    @_jit
    def _paint_plane(out, seg, ch, oy, ox, sy, sx, h, w):
        for y in range(h):
            for x in range(w):
                out[oy + y, ox + x, ch] = seg[sy + y, sx + x]
                out[oy + y, ox + x, 3] = 255

    @_jit
    def _fill_unpainted(out, painted, b, g, r):
        for y in range(out.shape[0]):
            for x in range(out.shape[1]):
                if not painted[y, x]:
                    out[y, x, 0] = b
                    out[y, x, 1] = g
                    out[y, x, 2] = r
                    out[y, x, 3] = 255

    @_jit
    def _fill_rect(out, y0, x0, y1, x1, b, g, r):
        for y in range(y0, y1):
            for x in range(x0, x1):
                out[y, x, 0] = b
                out[y, x, 1] = g
                out[y, x, 2] = r
                out[y, x, 3] = 255

    @_jit
    def _glass_under_clear(out, b, g, r):
        """BGRA from a reader that leaves unpainted pixels clear (alpha 0): those become the glass color."""
        for y in range(out.shape[0]):
            for x in range(out.shape[1]):
                if out[y, x, 3] == 0:
                    out[y, x, 0] = b
                    out[y, x, 1] = g
                    out[y, x, 2] = r
                out[y, x, 3] = 255
else:
    def _paint_rgb(out, seg, oy, ox, sy, sx, h, w):
        out[oy:oy + h, ox:ox + w, :3] = seg[sy:sy + h, sx:sx + w, 2::-1]
        out[oy:oy + h, ox:ox + w, 3] = 255

    def _paint_grey(out, seg, oy, ox, sy, sx, h, w):
        out[oy:oy + h, ox:ox + w, :3] = seg[sy:sy + h, sx:sx + w, None]
        out[oy:oy + h, ox:ox + w, 3] = 255

    def _paint_plane(out, seg, ch, oy, ox, sy, sx, h, w):
        out[oy:oy + h, ox:ox + w, ch] = seg[sy:sy + h, sx:sx + w]
        out[oy:oy + h, ox:ox + w, 3] = 255

    def _fill_unpainted(out, painted, b, g, r):
        m = ~painted.astype(bool)
        out[m] = (b, g, r, 255)

    def _fill_rect(out, y0, x0, y1, x1, b, g, r):
        out[y0:y1, x0:x1] = (b, g, r, 255)

    def _glass_under_clear(out, b, g, r):
        m = out[..., 3] == 0
        out[m] = (b, g, r, 255)
        out[..., 3] = 255


class Canvas:
    """A BGRx tile painted piece by piece; the glass color only where nothing was painted."""
    __slots__ = ("out", "rects", "area")

    def __init__(self, w, h):
        self.out = np.empty((h, w, 4), np.uint8)
        self.rects = []
        self.area = 0

    def put(self, seg, oy, ox, sy, sx, h, w):
        """seg[sy:sy+h, sx:sx+w] at out[oy:oy+h, ox:ox+w]: RGB (or more samples, the first three used), or gray
        ((h, w) or (h, w, 1))."""
        if h <= 0 or w <= 0:
            return
        if seg.ndim == 3 and seg.shape[2] == 1:
            seg = seg[..., 0]
        if seg.ndim == 2:
            _paint_grey(self.out, seg, oy, ox, sy, sx, h, w)
        else:
            _paint_rgb(self.out, seg, oy, ox, sy, sx, h, w)
        self._painted(oy, ox, h, w)

    def put_plane(self, seg, plane, oy, ox, sy, sx, h, w):
        """One color plane (0 red, 1 green, 2 blue) of a separately stored RGB tile; call `painted` once
        all three are in."""
        if h > 0 and w > 0:
            if seg.ndim == 3:
                seg = seg[..., 0]
            _paint_plane(self.out, seg, 2 - plane, oy, ox, sy, sx, h, w)

    def fill(self, glass, oy, ox, h, w):
        """The glass color (r, g, b) over a rectangle (not counted as painted)."""
        _fill_rect(self.out, oy, ox, oy + h, ox + w, glass[2], glass[1], glass[0])

    def _painted(self, oy, ox, h, w):
        self.rects.append((oy, ox, h, w))
        self.area += h * w

    painted = _painted

    def done(self, glass):
        """The tile: (h, w, 4) uint8 BGRx. `glass` is the background (r, g, b)."""
        h, w = self.out.shape[:2]
        if self.area < h * w:                      # some of it unpainted (or painted twice: then a cheap check)
            if not self.rects:
                _fill_rect(self.out, 0, 0, h, w, glass[2], glass[1], glass[0])
            else:
                m = np.zeros((h, w), np.uint8)
                for y, x, rh, rw in self.rects:
                    m[y:y + rh, x:x + rw] = 1
                _fill_unpainted(self.out, m, glass[2], glass[1], glass[0])
        return self.out


def glass_under_clear(bgra, glass):
    """In place: pixels a reader left clear (alpha 0) become the glass color (r, g, b); alpha 255."""
    _glass_under_clear(bgra, glass[2], glass[1], glass[0])
    return bgra
