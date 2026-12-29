"""The wand: brush over tissue and select what looks like it, with its outline found by matting.

Built like an image editor's selection tools, in two stages (Quick Selection, then Refine Edge):

1. What was brushed. A color counts as wanted once the brush has passed over more than a sprinkle of it;
   Ctrl / Alt strokes ("not this") pull colors down. Each brush circle also records a neighborhood look
   (the average and spread of color over the brush's scale: tissue is texture). A light minority under
   the brush (glass, a cleft) is not sampled.
2. Rough region. The selection grows through pixels whose neighborhood matches a brushed look, never
   through light pixels (unless brushed on purpose) or "not this", and not across a strong edge the brush
   center hasn't crossed (an edge between two pieces of the same color still separates them). Dark pixels
   inside it (nuclei) don't stop it.
3. The outline, by matting. Around the rough region's edge: what is surely in (the region well inside, and
   the brush center's track), what is surely out (beyond the band, glass-white, "not this", look-alikes
   across a standing edge), and the band left undecided; unbrushed or pale edge pixels are left to
   matting. Closed-form matting (`matting.py`) gives every unsure pixel its share of foreground. The matte
   is smoothed once at the brush's scale, and the outline goes where it reaches EDGE_AT (0.4: where the
   tissue ends), traced at twice the view's detail and smoothed along its length. A white cleft between
   two dark rims gets a share near 0 however narrow, a dark rim near 1.
4. Holes: specks under half a brush circle, and small light gaps fully enclosed by the selection, are
   filled; a patch of other tissue, big holes (a ring's middle), ones marked "not this" and anything open
   to the outside (a cleft) stay out.

While brushing, a quick estimate of the shares (each undecided pixel against the average tissue and
background colors around it) shows the selection; exact matting runs once, for the shape.
Coordinates are the view image's pixels (x right, y down); the viewer maps them to slide pixels."""
import math

import cv2
import numpy as np
import shapely
from scipy import ndimage as ndi
from shapely.geometry import Polygon

from . import matting
from .annotations import polygonal

BITS = 5                     # color histograms: 32 levels per Lab channel
SCALE = 0.4                  # the neighborhood a pixel's look is averaged over: this share of the brush
SCALE_MIN, SCALE_MAX = 1.5, 20.0   # radius (Gaussian sigma, view pixels)
ENOUGH = 0.02                # a color counts fully once brushed this share of one brush circle's pixels
LIGHT_SHARE = 0.5            # under the brush, light pixels making up less than this share are gaps
GLASS_L = 228                # 8-bit L: glass (and clefts, white spaces) is at least this light; tissue isn't
LIGHT_GAP = 25               # light: this much lighter (8-bit L) than the view's tissue around it ...
NOT_WEIGHT = 4.0             # how strongly "not this" colors count as background
HIST_SPREAD = 1.2            # brushed colors count for nearby shades too (color-table steps): scan noise
SPREAD_MIN = np.array([3.0, 2.0, 2.0], np.float32)   # a look's spread (8-bit Lab) is never tighter ...
SPREAD_MAX = np.array([16.0, 8.0, 8.0], np.float32)  # ... nor looser than this
MATCH = 3.0                  # a neighborhood matches a brushed look within this many spreads
SAME = 1.5                   # a brush circle this close to a look already wanted adds no new one
MAX_LOOKS = 48
LEVEL_STEP = 1.2             # one wheel notch while brushing: this much choosier (down) or less choosy (up)
LEVELS = 8                   # notches each way from normal
CLEARLY_NOT = 0.1            # below this foreground probability a pixel is clearly not what was brushed
WALL_K = 1.8                 # an edge this many times the brushed tissue's own changes is a wall ...
WALL_MIN = 1.5               # ... and never weaker than this (8-bit Lab per pixel, averaged look)
WALL_GAP = 2                 # view pixels: gaps in walls up to about twice this are closed
CLEAR = 0.35                 # walls within this share of the brush radius of the brush's track are cleared
BAND = 1.0                   # the undecided band reaches this many averaging scales (plus 4 px) each side
SURE_LO, SURE_HI = 0.15, 0.85   # the quick estimate is trusted outside this range of shares
SPECK = 0.5                  # enclosed holes smaller than this share of a brush circle are filled, any color
GAP_SHARE = 0.5              # a hole is a gap (and filled) when at least this share of it is light
HOLE_SHARE = 0.05            # enclosed holes smaller than this share of the selection are filled ...
PINHOLE = 12                 # ... and always those smaller than this many view pixels
HALF_SIGMA = 8.0             # from this averaging scale up (big brushes), matting runs at half resolution
EDGE_SCALE = 0.25            # the matte is smoothed over this many averaging scales (a big brush: a coarser edge)
EDGE_AT = 0.4                # the outline is where the matte (the tissue's share) reaches this
ALPHA_SMOOTH = 2.5           # view pixels: ... and never less than this
OUTLINE_SMOOTH = 1.5         # view pixels: the outline is smoothed along its length over about this much
SIMPLIFY = 0.35              # view pixels: polygon corners closer than this to the outline are dropped


def sigma_for(radius):
    return min(SCALE_MAX, max(SCALE_MIN, radius * SCALE))


class Prepared:
    """What a stroke needs from the view and that doesn't depend on the stroke (NumPy / OpenCV only, so it
    can be made on a worker thread while the view is still)."""

    def __init__(self, rgb, radius, valid=None):
        h, w = rgb.shape[:2]
        self.h, self.w = h, w
        self.radius = float(radius)
        self.sigma = sigma_for(radius)
        self.valid = np.ones((h, w), bool) if valid is None else valid.astype(bool)
        smooth = cv2.GaussianBlur(rgb, (0, 0), 0.6)                # a touch of smoothing: scan noise
        self.img = rgb.astype(np.float32) / 255.0                  # for matting: the colors as shown
        lab = cv2.cvtColor(smooth, cv2.COLOR_RGB2Lab)
        q = (lab >> (8 - BITS)).astype(np.int32)
        self.cidx = (q[..., 0] << (2 * BITS)) | (q[..., 1] << BITS) | q[..., 2]   # each pixel's color bin
        self.view_hist = np.bincount(self.cidx[self.valid], minlength=1 << (3 * BITS)).astype(np.float32)
        # light: clearly lighter than the darker tissue around it (glass, a cleft, a gap in the tissue)
        L = lab[..., 0].astype(np.float32)
        local = cv2.GaussianBlur(L, (0, 0), max(3.0, self.sigma))
        self.glass = L >= GLASS_L                                  # glass-white: glass, clefts, white spaces
        self.light = (L > local + LIGHT_GAP) | self.glass
        # edges between kinds of tissue: changes of the averaged look, thin lines along their crests
        look = cv2.GaussianBlur(lab.astype(np.float32), (0, 0), self.sigma)
        self.look = look
        self.F = look.reshape(-1, 3)
        self.F2 = self.F * self.F
        g = np.zeros((h, w), np.float32)
        gxs, gys = np.zeros_like(g), np.zeros_like(g)
        for c in range(3):
            gx = cv2.Sobel(look[..., c], cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(look[..., c], cv2.CV_32F, 0, 1, ksize=3)
            m = cv2.magnitude(gx, gy) * 0.125
            more = m > g
            np.copyto(g, m, where=more)
            np.copyto(gxs, gx, where=more)
            np.copyto(gys, gy, where=more)
        self.grad = g
        self.crest = _crests(g, gxs, gys)


def _crests(g, gx, gy):
    """Pixels on the crest of a change: no weaker than both neighbors across it (as in Canny)."""
    p = np.pad(g, 1, mode="edge")
    ax, ay = np.abs(gx), np.abs(gy)
    across_x = ay <= 0.4142 * ax
    across_y = ax <= 0.4142 * ay
    diag = ~(across_x | across_y)
    same = (gx * gy) > 0
    crest = across_x & (g >= p[1:-1, 2:]) & (g >= p[1:-1, :-2])
    crest |= across_y & (g >= p[2:, 1:-1]) & (g >= p[:-2, 1:-1])
    crest |= diag & same & (g >= p[2:, 2:]) & (g >= p[:-2, :-2])
    crest |= diag & ~same & (g >= p[2:, :-2]) & (g >= p[:-2, 2:])
    return crest


def _sqdist(F, F2, look):
    """Squared distance of every row of F to a look (mean, spread), in spreads: F2 @ w - 2 F @ (m w) + c."""
    mean, spread = look
    wgt = (1.0 / (spread * spread)).astype(np.float32)
    d = F2 @ wgt
    d -= 2.0 * (F @ (mean * wgt).astype(np.float32))
    d += float((mean * mean * wgt).sum())
    return d


def _smooth_hist(hist):
    n = 1 << BITS
    return ndi.gaussian_filter(hist.reshape(n, n, n), HIST_SPREAD, mode="constant").ravel()


def _ring(c, smooth=None):
    pts = c.reshape(-1, 2).astype(np.float64) / 2.0 + 0.25   # back to view pixels (traced at twice the size)
    smooth = OUTLINE_SMOOTH if smooth is None else smooth
    if len(pts) >= 12 and smooth > 0:
        # smoothed along the outline (each point moved toward its neighbors, a Gaussian over about
        # OUTLINE_SMOOTH view px of outline): short spikes and fibers go, long features (a cleft) stay
        sig = smooth * 2.0                             # points are about half a view pixel apart
        if len(pts) < 8 * sig:                         # a small ring: no more than a quarter of it
            sig = len(pts) / 8.0
        k = int(3 * sig)
        wts = np.exp(-0.5 * (np.arange(-k, k + 1) / sig) ** 2)
        wts /= wts.sum()
        ext = np.concatenate([pts[-k:], pts, pts[:k]])
        pts = np.stack([np.convolve(ext[:, 0], wts, mode="valid"), np.convolve(ext[:, 1], wts, mode="valid")], 1)
    return [tuple(p) for p in pts] if len(pts) >= 3 else None


class WandStroke:
    """One press-drag-release of the wand over a prepared view.

    view: a `Prepared` (or an RGB (H, W, 3) uint8 array, prepared here with `radius` and `valid`).
    base: an existing shape (bool mask, view pixels) the stroke adds to. strict: above 1 tighter."""

    def __init__(self, view, radius=None, valid=None, strict=1.0, base=None):
        if not isinstance(view, Prepared):
            view = Prepared(view, radius if radius is not None else 13, valid)
        self.v = v = view
        self.h, self.w = v.h, v.w
        self.sigma = v.sigma
        self.strict = max(0.25, float(strict))
        nb = 1 << (3 * BITS)
        self.fg_hist = np.zeros(nb, np.float32)                    # colors brushed
        self.not_hist = np.zeros(nb, np.float32)                   # colors brushed with "not this"
        self.seed = np.zeros((self.h, self.w), bool)               # pixels brushed
        self.not_mask = np.zeros((self.h, self.w), bool)           # pixels brushed with "not this"
        self.path = np.zeros((self.h, self.w), np.uint8)           # the brush center's track
        self.looks, self.nots = [], []                             # brushed neighborhood looks (mean, spread)
        self.near2 = np.full(self.h * self.w, np.inf, np.float32)  # squared distance to the nearest look
        self.not2 = np.full(self.h * self.w, np.inf, np.float32)   # ... "not this" look
        self.walls = None
        self._wall_t = None                                        # wall strength at normal choosiness
        self.level = 0                                             # choosiness, in wheel notches (set_level)
        self.cleared = np.zeros((self.h, self.w), np.uint8)
        self.base = base if base is not None and base.any() else None
        self.light_ok = False                                      # brushed mostly light areas on purpose
        self._last = None
        self._state = None                                         # the last result (see _compute)
        self._stages = None                                        # stages 1-3 up to the quick estimate (_compute)

    # ---------------------------------------------------------------- brushing
    def _disc(self, cx, cy, r):
        x0, x1 = max(0, int(cx - r)), min(self.w, int(cx + r) + 1)
        y0, y1 = max(0, int(cy - r)), min(self.h, int(cy + r) + 1)
        if x0 >= x1 or y0 >= y1:
            return None
        yy, xx = np.mgrid[y0:y1, x0:x1]
        inside = ((xx - cx) ** 2 + (yy - cy) ** 2 <= r * r) & self.v.valid[y0:y1, x0:x1]
        return (yy[inside], xx[inside]) if inside.any() else None

    def _standing(self):
        return self.walls & (self.cleared == 0)

    def _centre_side(self, pix, cx, cy):
        """The part of a brush circle on its center's side of any standing wall (a circle overlapping an
        edge samples only the tissue its center is on)."""
        if self.walls is None:
            return pix
        yy, xx = pix
        y0, x0 = yy.min(), xx.min()
        crop = np.zeros((yy.max() - y0 + 1, xx.max() - x0 + 1), np.uint8)
        free = ~(self.walls[yy, xx] & (self.cleared[yy, xx] == 0))
        crop[yy[free] - y0, xx[free] - x0] = 1
        if not crop.any():
            return pix
        n, lab = cv2.connectedComponents(crop, connectivity=4)
        c = (min(max(int(cy) - y0, 0), crop.shape[0] - 1), min(max(int(cx) - x0, 0), crop.shape[1] - 1))
        k = lab[c]
        if k == 0:                                     # the center is on the wall: the nearest side
            on = np.argwhere(lab > 0)
            k = lab[tuple(on[np.argmin(((on - np.array(c)) ** 2).sum(1))])]
        side = lab[yy - y0, xx - x0] == k
        return yy[side], xx[side]

    def _make_walls(self, pix):
        """Walls, from the first brush circle: crests of changes of the averaged look clearly stronger than
        inside the brushed tissue, as thin lines; a crest carries on through weaker stretches."""
        inner = float(np.percentile(self.v.grad[pix], 90))
        self._wall_t = max(WALL_MIN, inner * WALL_K)            # the wall strength at normal choosiness
        self.walls = self._walls_at(self._wall_t / self.strict)

    def _walls_at(self, t):
        """The walls for wall strength t (see _make_walls)."""
        g, crest = self.v.grad, self.v.crest
        weak = (crest & (g > t * 0.5)).astype(np.uint8)
        n, lab = cv2.connectedComponents(weak, connectivity=8)
        strong = np.zeros(n, bool)
        strong[lab[crest & (g > t)]] = True
        strong[0] = False
        walls = cv2.dilate(strong[lab].astype(np.uint8), np.ones((3, 3), np.uint8))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * WALL_GAP + 1, 2 * WALL_GAP + 1))
        return cv2.morphologyEx(walls, cv2.MORPH_CLOSE, k).astype(bool)

    def set_level(self, level):
        """How choosy the stroke is, in wheel notches from normal (0): each notch up asks LEVEL_STEP times more
        alike (looks, colors, weaker edges as walls), each down as much less. The brushing is kept; the
        selection is worked out again."""
        level = max(-LEVELS, min(LEVELS, int(level)))
        if level == self.level:
            return
        self.level = level
        self.strict = LEVEL_STEP ** level
        if self._wall_t is not None:
            self.walls = self._walls_at(self._wall_t / self.strict)
        self._state = None
        self._stages = None

    def _stamp(self, cx, cy, r, negative):
        pix = self._disc(cx, cy, r)
        if pix is None:
            return
        if negative:
            self._add_look(pix, self.nots, self.not2)
            new = ~self.not_mask[pix]
            self.not_hist += np.bincount(self.v.cidx[pix][new], minlength=self.not_hist.size)
            self.not_mask[pix] = True
            return
        if self.walls is None:
            self._make_walls(pix)
        side = self._centre_side(pix, cx, cy)
        # the pixels right around the center are always what is being brushed (a thin band the center is
        # on, even where its edges cut the circle up)
        cr = max(1.0, r * CLEAR)
        core = (pix[0] - cy) ** 2 + (pix[1] - cx) ** 2 <= cr * cr
        y0, x0 = pix[0].min(), pix[1].min()             # (the circle's own box, not the whole view)
        sidemask = np.zeros((pix[0].max() - y0 + 1, pix[1].max() - x0 + 1), bool)
        sidemask[side[0] - y0, side[1] - x0] = True
        take = sidemask[pix[0] - y0, pix[1] - x0] | core
        light = self.v.light[pix]
        if light.mean() >= LIGHT_SHARE:
            self.light_ok = True                               # brushing light areas themselves
        if 0 < light.mean() < LIGHT_SHARE:                     # a light minority under the brush circle: gaps
            take &= ~light                                     # (glass, a cleft), not the tissue being brushed
        sample = (pix[0][take], pix[1][take])
        if not len(sample[0]):
            return
        new = ~self.seed[sample]
        self.fg_hist += np.bincount(self.v.cidx[sample][new], minlength=self.fg_hist.size)
        self._add_look(sample, self.looks, self.near2)
        self.seed[sample] = True
        cv2.circle(self.cleared, (int(round(cx)), int(round(cy))), max(1, int(round(cr))), 1, -1)   # walls cleared

    def _add_look(self, pix, looks, dist2):
        """The neighborhood look under a brush circle (its average and how much it varies), unless one
        already wanted covers it."""
        if not len(pix[0]):
            return
        f = self.v.look[pix]
        mean = f.mean(0)
        spread = np.clip(f.std(0) * 1.5, SPREAD_MIN, SPREAD_MAX)
        if len(looks) >= MAX_LOOKS or any((((mean - m) / sp) ** 2).sum() < SAME * SAME for m, sp in looks):
            return
        looks.append((mean, spread))
        np.minimum(dist2, _sqdist(self.v.F, self.v.F2, (mean, spread)), out=dist2)

    def add(self, cx, cy, r, negative=False):
        """brush(), then the selection as a bool mask (the quick estimate, for the preview)."""
        self.brush(cx, cy, r, negative)
        return self.preview()

    def brush(self, cx, cy, r, negative=False):
        """Brush a circle at (cx, cy), radius r (view pixels), filling in the path from the last one."""
        pts = [(cx, cy)]
        if self._last is not None:
            lx, ly = self._last
            n = int(math.hypot(cx - lx, cy - ly) / max(1.0, r * 0.5))
            pts = [(lx + (cx - lx) * i / (n + 1), ly + (cy - ly) * i / (n + 1)) for i in range(1, n + 1)] + pts
            if not negative:
                cv2.line(self.path, (int(round(lx)), int(round(ly))), (int(round(cx)), int(round(cy))), 1, 3)
        elif not negative:
            cv2.circle(self.path, (int(round(cx)), int(round(cy))), 1, 1, -1)
        for x, y in pts:
            self._stamp(x, y, r, negative)
        self._last = (cx, cy)
        self._state = None
        self._stages = None

    def set_base(self, base):
        """The shape this stroke adds to, anew (it changed since the press): the result is worked out again
        on top of it, the brushing kept."""
        self.base = base if base is not None and base.any() else None
        self._state = None

    def end_segment(self):
        """Ctrl / Alt was pressed or let go: the next circle doesn't join a line to the last."""
        self._last = None

    # ---------------------------------------------------------------- stages 1-3
    def _prob(self):
        """How much every pixel looks like what was brushed, 0..1: 1 for a color (or a close shade) the brush
        has passed over more than a sprinkle of, less for one it barely touched, 0 for one it never did;
        taken down where "not this" claims the color."""
        pf = _smooth_hist(self.fg_hist)
        if not self.fg_hist.any():
            return np.zeros((self.h, self.w), np.float32)
        enough = max(4.0, ENOUGH * math.pi * self.v.radius ** 2) * self.strict
        like = np.clip(pf / enough, 0, 1)              # a color the brush passed over more than a sprinkle of
        if self.not_hist.any():
            pn = _smooth_hist(self.not_hist) / float(self.not_hist.sum())
            pfn = pf / max(float(self.fg_hist.sum()), 1.0)
            like *= pfn / (pfn + NOT_WEIGHT * pn + 1e-12)
        p = like.astype(np.float32)[self.v.cidx]
        return cv2.GaussianBlur(p, (0, 0), 1.0)              # one noisy pixel doesn't decide anything

    def _region(self, p):
        """Stage 2: the rough region (bool), connected to what was brushed."""
        # the neighborhood (texture) looks like a brushed look; dark pixels in it (nuclei, basal cells) are
        # part of the tissue whatever their own color
        m2 = (MATCH / self.strict) ** 2
        allowed = (self.near2 < m2).reshape(self.h, self.w) & self.v.valid & ~self.not_mask
        if not self.light_ok:                         # glass, clefts and gaps are never tissue
            allowed &= ~self.v.light
        if self.nots:
            allowed &= ~((self.not2 < m2) & (self.not2 < self.near2)).reshape(self.h, self.w)
        if self.walls is not None:
            allowed &= ~self._standing()
        n, lab = cv2.connectedComponents(allowed.astype(np.uint8), connectivity=4)
        keep = np.zeros(n, bool)
        keep[lab[self.seed]] = True
        keep[0] = False
        return keep[lab]

    def _fill_holes(self, m, limit, p=None):
        """Fill the gaps in m: background regions (8-connected) fully enclosed by it (not touching the view's
        edge), holding no "not this", either tiny (pinholes) or smaller than `limit` pixels and mostly gap
        rather than tissue: light (white spaces, small vessels) or, with `p`, clearly unlike anything
        brushed. A patch of another tissue inside the selection stays a hole."""
        n, lab, stats, _ = cv2.connectedComponentsWithStats((~m).astype(np.uint8), connectivity=8)
        if n <= 1:
            return m
        area = stats[:, cv2.CC_STAT_AREA]
        gap_px = self.v.light if p is None else (self.v.light | (p < CLEARLY_NOT))
        gapness = np.bincount(lab.ravel(), weights=gap_px.ravel().astype(np.float64), minlength=n) / np.maximum(area, 1)
        small = max(PINHOLE, SPECK * math.pi * self.v.radius ** 2)
        fill = (area < small) | ((area < limit) & (gapness >= GAP_SHARE))
        fill[0] = False
        fill[np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))] = False
        if self.not_mask.any():
            fill[np.unique(lab[self.not_mask & ~m])] = False
        return m | fill[lab]

    def _trimap(self, p, region):
        """Stage 3's zones, in a crop around the region: (crop slices, surely in, surely out, undecided)."""
        h, w = self.h, self.w
        band = int(math.ceil(BAND * self.sigma)) + 4
        solid = self._fill_holes(region, max(PINHOLE, 4 * math.pi * self.v.radius ** 2))
        x, y, bw, bh = cv2.boundingRect(solid.astype(np.uint8))
        y0, x0 = max(0, y - band - 2), max(0, x - band - 2)
        y1, x1 = min(h, y + bh + band + 2), min(w, x + bw + band + 2)
        sl = (slice(y0, y1), slice(x0, x1))
        s = solid[sl]
        inside = cv2.distanceTransform(s.astype(np.uint8), cv2.DIST_L2, 3)
        outside = cv2.distanceTransform((~s).astype(np.uint8), cv2.DIST_L2, 3)
        pc = p[sl]
        # surely in: well inside the region, and the brush center's own track where it looks brushed (the
        # rest of a brush circle may reach over an edge: matting decides there)
        fg = (inside > band) | ((self.cleared[sl] > 0) & (pc >= 0.5))
        # surely out: beyond the band, "not this", off the slide (and glass-white, below). Pixels of colors
        # never brushed near the edge are left to matting, which compares them with the tissue and the
        # background around them: the outer layer of a tissue (basal cells) often differs from its inside
        bg = (outside > band) | self.not_mask[sl] | ~self.v.valid[sl]
        if self.walls is not None:                    # across a standing edge is out, however alike
            near = (outside <= band) & ~s
            walls = self._standing()[sl]
            n, lab = cv2.connectedComponents((s | (near & ~walls)).astype(np.uint8), connectivity=4)
            reach = np.zeros(n, bool)
            reach[lab[s]] = True
            reach[0] = False
            # (only what looks like the selected tissue: that is what would leak; the region's own edge pixels
            # just beyond the edge line are left to matting)
            alike = (self.near2.reshape(h, w)[sl] < (MATCH / self.strict) ** 2)
            bg |= near & ~walls & ~reach[lab] & alike
        if not self.light_ok:
            bg |= self.v.glass[sl] & ~s                # glass-white outside the region: glass, a cleft
        fg &= ~(self.not_mask[sl] | ~self.v.valid[sl])
        bg &= ~fg
        return sl, fg, bg, ~(fg | bg)

    def _quick_alpha(self, sl, fg, bg, unknown):
        """Each undecided pixel against the average colors of the surely-in and surely-out pixels around
        it (a fast stand-in for matting, for the preview)."""
        img = self.v.img[sl]
        a = fg.astype(np.float32)
        yy, xx = np.nonzero(unknown)
        if not len(yy):
            return a
        q = 4 if self.sigma >= 6 else 2                 # the averages are smooth: worked out at a quarter (half) size
        ch, cw = fg.shape
        small = (max(1, cw // q), max(1, ch // q))
        im_s = cv2.resize(img, small, interpolation=cv2.INTER_AREA)
        s = max(1.0, 1.5 * self.sigma / q)

        def mean(m):
            ms = cv2.resize(m.astype(np.float32), small, interpolation=cv2.INTER_AREA)
            wgt = cv2.GaussianBlur(ms, (0, 0), s)
            return cv2.GaussianBlur(im_s * ms[..., None], (0, 0), s) / np.maximum(wgt, 1e-6)[..., None], wgt

        F, wf = mean(fg)
        B, wb = mean(bg)
        ys, xs = np.minimum(yy // q, small[1] - 1), np.minimum(xx // q, small[0] - 1)
        c, f, b = img[yy, xx], F[ys, xs], B[ys, xs]
        d = f - b
        al = ((c - b) * d).sum(1) / np.maximum((d * d).sum(1), 1e-6)
        al = np.where(wb[ys, xs] < 1e-3, 1.0, np.where(wf[ys, xs] < 1e-3, 0.0, al))
        a[yy, xx] = np.clip(al, 0, 1)
        return a

    def _compute(self, exact):
        """The selection: (crop slices, alpha in the crop, kept mask in the crop, full-view mask)."""
        if self._state is not None and (self._state[0] or not exact):
            return self._state[1]
        h, w = self.h, self.w
        empty = (None, None, None, np.zeros((h, w), bool) if self.base is None else self.base.copy())
        if not self.seed.any():
            self._state = (exact, empty)
            return empty
        if self._stages is None:
            p = self._prob()
            region = self._region(p)
            if not region.any():
                self._state = (exact, empty)
                return empty
            sl, fg, bg, unknown = self._trimap(p, region)
            guess = self._quick_alpha(sl, fg, bg, unknown)
            # kept until the next brush circle: letting go doesn't work them out again for the exact shape
            # (the same brushing gives the same zones and estimate; only the matting is new)
            self._stages = (sl, fg, bg, unknown, guess)
        sl, fg, bg, unknown, guess = self._stages
        if exact and unknown.any():
            # exact matting where the quick estimate is unsure (and a little around it); its clear answers
            # elsewhere stand
            unsure = unknown & (guess > SURE_LO) & (guess < SURE_HI)
            unsure = cv2.dilate(unsure.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & unknown
            value = np.where(unknown, (guess >= 0.5).astype(np.float32), fg.astype(np.float32))
            img = self.v.img[sl]
            if self.sigma >= HALF_SIGMA:
                # a big brush selects coarsely: matting at half the resolution (a quarter of the pixels),
                # the matte enlarged back
                ch, cw = unsure.shape
                hs = (max(2, cw // 2), max(2, ch // 2))
                img2 = cv2.resize(img, hs, interpolation=cv2.INTER_AREA)
                uns2 = cv2.resize(unsure.astype(np.uint8), hs, interpolation=cv2.INTER_NEAREST).astype(bool)
                val2 = cv2.resize(value, hs, interpolation=cv2.INTER_AREA)
                gue2 = cv2.resize(guess, hs, interpolation=cv2.INTER_AREA)
                val2 = np.where(uns2, val2, (val2 >= 0.5).astype(np.float32))
                a2 = matting.solve(np.ascontiguousarray(img2), ~uns2, val2, uns2, guess=gue2)
                solved = cv2.resize(a2, (cw, ch), interpolation=cv2.INTER_LINEAR)
            else:
                solved = matting.solve(np.ascontiguousarray(img), ~unsure, value, unsure, guess=guess)
            alpha = np.where(unsure, solved, np.where(unknown, guess, fg.astype(np.float32)))
        else:
            alpha = guess
        # one smoothing of the matte, at the brush's scale: features of the edge smaller than that (a fiber
        # poking in, a wedge cutting in) fade, bigger ones stay; spikes and notches alike. Glass-white is never
        # added by it, so a cleft stays open.
        raw = np.where(fg, 1.0, np.where(bg, 0.0, alpha)).astype(np.float32)
        edge_s = max(ALPHA_SMOOTH, EDGE_SCALE * self.sigma)
        pad = int(3 * edge_s) + 1
        sm = cv2.GaussianBlur(np.pad(raw, pad, mode="edge"), (0, 0), edge_s)[pad:-pad, pad:-pad]
        # the outline where the tissue's share reaches EDGE_AT: the edge is where the tissue ends, not where
        # it is half gone (rescaled so EDGE_AT -> 0.5 and every later step keeps cutting at one half)
        sm = np.where(sm < EDGE_AT, sm * (0.5 / EDGE_AT), 0.5 + (sm - EDGE_AT) * (0.5 / (1.0 - EDGE_AT)))
        sm = np.where(self.v.glass[sl] & (raw < EDGE_AT), np.minimum(sm, 0.49), sm).astype(np.float32)
        alpha = sm
        m = (alpha >= 0.5) | (fg & (self.cleared[sl] > 0))
        n, lab = cv2.connectedComponents(m.astype(np.uint8), connectivity=4)
        keep = np.zeros(n, bool)
        track = fg & (self.cleared[sl] > 0)
        keep[lab[track] if track.any() else lab[fg]] = True
        keep[0] = False
        m = keep[lab]
        full = np.zeros((h, w), bool)
        full[sl] = m
        full = self._fill_holes(full, max(PINHOLE, HOLE_SHARE * float(full.sum())))
        m = full[sl]
        if self.base is not None:
            full |= self.base
        res = (sl, alpha, m, full)
        self._state = (exact, res)
        return res

    # ---------------------------------------------------------------- results
    def preview(self):
        """The selection while brushing (quick estimate of the edge)."""
        return self._compute(False)[3]

    def rough(self):
        """The selection's region alone, without the edge work (tens of ms where preview takes tenths of a
        second on a big selection): shown at once after the choosiness changes, until the preview is ready."""
        if not self.seed.any():
            return np.zeros((self.h, self.w), bool) if self.base is None else self.base.copy()
        region = self._region(self._prob())
        return region if self.base is None else region | self.base

    def final_mask(self):
        """The selection with its edge found by matting."""
        return self._compute(True)[3]

    def polygon(self, exact=True):
        """The selection as a shapely (Multi)Polygon in view pixels, holes included: the line where the
        matte crosses one half, traced at twice the view's detail. `exact` False: the preview's quick edge
        instead of matting (a few tenths of a second sooner; shown until the exact one is ready)."""
        sl, alpha, m, full = self._compute(exact)
        if sl is None and not full.any():
            return Polygon()
        h, w = self.h, self.w
        soft = full.astype(np.float32)
        if sl is not None:
            # inside the crop: the matte where it decides the edge, kept pieces and filled holes otherwise
            edge = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~cv2.erode(
                m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            crop = soft[sl]
            crop[edge] = np.where(full[sl][edge], np.maximum(alpha[edge], 0.5), np.minimum(alpha[edge], 0.499))
        # traced in the selection's box (and 3 px around: nothing outside it reaches one half), the same
        # outline as over the whole view, far quicker
        rows, cols = np.flatnonzero(full.any(1)), np.flatnonzero(full.any(0))
        if not len(rows):
            return Polygon()
        y0, y1 = max(0, rows[0] - 3), min(h, rows[-1] + 4)
        x0, x1 = max(0, cols[0] - 3), min(w, cols[-1] + 4)
        big = cv2.resize(soft[y0:y1, x0:x1], ((x1 - x0) * 2, (y1 - y0) * 2), interpolation=cv2.INTER_LINEAR)
        big = (big >= 0.5).astype(np.uint8)
        contours, hier = cv2.findContours(big, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE, offset=(2 * x0, 2 * y0))
        if hier is None:
            return Polygon()
        hier = hier[0]
        sm = OUTLINE_SMOOTH
        polys = []
        for i, c in enumerate(contours):
            if hier[i][3] != -1:
                continue
            shell = _ring(c, sm)
            if shell is None:
                continue
            holes = []
            j = hier[i][2]
            while j != -1:
                r = _ring(contours[j], sm)
                if r is not None:
                    holes.append(r)
                j = hier[j][0]
            poly = shapely.simplify(Polygon(shell, holes), SIMPLIFY, preserve_topology=True)
            polys.append(poly if poly.is_valid else shapely.make_valid(poly))
        if not polys:
            return Polygon()
        return polygonal(polys[0] if len(polys) == 1 else shapely.union_all(polys))
