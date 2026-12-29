"""Spatial measures for Quantify: bands around a tumor's edge, and neighbors between cell
classes. No Qt.

Everything is worked out in micrometers from the slide's own pixel size (x and y apart, should they differ), so a
500 µm band is 500 µm on a 20x slide and on a 40x one. Positions come in and go out as the slide's level-0 pixels.

The edge: the tumor layer is drawn into a grid at a few µm per cell, and every cell gets its signed distance to the
*front* (negative inside, positive outside), the front being the parts of the outline with tissue beyond them. Where
the tumor meets glass (a cut edge, the tissue's own edge) there is no front, so no margin is measured from there."""
import cv2
import numpy as np
import shapely
from scipy.spatial import cKDTree

from . import features

CELL_UM = 4.0                 # the distance grid's cell, µm (2 µm for bands under 40 µm)
MAX_CELLS = 40_000_000        # a grid bigger than this gets coarser cells (memory)
SLIVER_UM = 50.0              # tissue outside the outline thinner than this is not a front (a line drawn a bit inside)
CHUNK = 4_000_000


def pixel_size(slide, mpp=None):
    """(µm per pixel across, µm per pixel down), or None when the slide has no pixel size."""
    xy = getattr(slide, "mpp_xy", None)
    if xy and all(v and 0.05 <= v <= 50 for v in xy):
        return float(xy[0]), float(xy[1])
    mpp = mpp if mpp is not None else getattr(slide, "mpp", None)
    return (float(mpp), float(mpp)) if mpp else None


def bands(opts):
    """The bands asked for: [(name, from µm, to µm)], inside negative, deepest first. None is no limit."""
    def n(v):
        return f"{v:g}"
    if opts.get("mode") == "bands":
        step, reach = float(opts["step"]), float(opts["reach"])
        cuts = [float(v) for v in np.arange(0, reach, step)] + [reach]
        out = [(f"inside over {n(reach)} µm", None, -reach)]
        out += [(f"inside {n(a)}–{n(b)} µm", -b, 0.0 - a) for a, b in reversed(list(zip(cuts, cuts[1:])))]
        out += [(f"outside {n(a)}–{n(b)} µm", a, b) for a, b in zip(cuts, cuts[1:])]
        return out
    m = float(opts["margin"])
    return [(f"margin (±{n(m)} µm)", -m, m), ("core", None, -m)]


def _polygons(g):
    if g.geom_type == "Polygon":
        return [g]
    return [p for q in getattr(g, "geoms", []) for p in _polygons(q)]


class EdgeMap:
    """One slide's signed distance to one layer's front."""

    def __init__(self, geom, tissue, mpp, xy, size, reach_out, cell_um=CELL_UM):
        """`geom`: the layer, level-0 px. `tissue`: the slide's tissue mask (features.MASK_MPP, laid out with `mpp`,
        the slide's mean pixel size, as features.tissue_mask makes it). `xy`: pixel size across and down. `size`: the
        slide's (width, height) in px, or None. `reach_out`: how far outside the layer is measured, µm."""
        sx, sy = xy
        self.xy = xy
        pad = reach_out + SLIVER_UM
        x0, y0, x1, y1 = geom.bounds
        x0, x1 = x0 * sx - pad, x1 * sx + pad
        y0, y1 = y0 * sy - pad, y1 * sy + pad
        if size is not None:
            x0, y0 = max(0.0, x0), max(0.0, y0)
            x1, y1 = min(size[0] * sx, x1), min(size[1] * sy, y1)
        c = float(cell_um)
        area = max(1.0, (x1 - x0) * (y1 - y0))
        c = max(c, (area / MAX_CELLS) ** 0.5)
        self.c, self.x0, self.y0 = c, x0, y0
        w, h = max(1, int(np.ceil((x1 - x0) / c))), max(1, int(np.ceil((y1 - y0) / c)))

        inside = self._draw(geom, h, w)
        cx = x0 + (np.arange(w) + 0.5) * c                  # cell centers, µm
        cy = y0 + (np.arange(h) + 0.5) * c
        to_mask = mpp / features.MASK_MPP
        tc = np.floor(cx / sx * to_mask).astype(np.int64)
        tr = np.floor(cy / sy * to_mask).astype(np.int64)
        okc, okr = (tc >= 0) & (tc < tissue.shape[1]), (tr >= 0) & (tr < tissue.shape[0])
        t = tissue[np.ix_(np.clip(tr, 0, tissue.shape[0] - 1), np.clip(tc, 0, tissue.shape[1] - 1))]
        t = t & okr[:, None] & okc[None, :]
        self.tissue = t

        k = 2 * max(1, int(round(SLIVER_UM / 2 / c))) + 1
        beyond = cv2.morphologyEx((t & ~inside).astype(np.uint8), cv2.MORPH_OPEN,
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)),
                                  borderType=cv2.BORDER_CONSTANT, borderValue=0)
        three = np.ones((3, 3), np.uint8)
        front_out = (beyond > 0) & (cv2.dilate(inside.astype(np.uint8), three) > 0)
        self.has_front = bool(front_out.any())
        self.d = None
        if not self.has_front:
            return
        front_in = inside & (cv2.dilate(front_out.astype(np.uint8), three) > 0)
        d = cv2.distanceTransform((~front_in).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        d_in = cv2.distanceTransform((~front_out).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        np.negative(d_in, out=d_in)
        np.copyto(d, d_in, where=inside)
        del d_in
        # from the other side's first cell to the line between them: half a cell less
        d -= np.where(inside, np.float32(-0.5), np.float32(0.5))
        d *= np.float32(c)
        self.d = d

    def _draw(self, geom, h, w):
        """Which cells have their center inside the shape: filled by OpenCV, the cells along the outline then asked
        of Shapely (OpenCV counts every cell a line touches)."""
        sx, sy = self.xy
        out = np.zeros((h, w), np.uint8)
        line = np.zeros((h, w), np.uint8)

        def ring(r):
            p = np.asarray(r.coords, np.float64)
            p = np.column_stack(((p[:, 0] * sx - self.x0) / self.c - 0.5, (p[:, 1] * sy - self.y0) / self.c - 0.5))
            return np.round(p * 16).astype(np.int32)
        for poly in sorted(_polygons(geom), key=lambda p: -shapely.Polygon(p.exterior).area):
            ext = ring(poly.exterior)
            holes = [ring(i) for i in poly.interiors]
            cv2.fillPoly(out, [ext], 1, shift=4)
            for hole in holes:
                cv2.fillPoly(out, [hole], 0, shift=4)
            cv2.polylines(line, [ext] + holes, True, 1, thickness=3, shift=4)
        r, q = np.nonzero(line)
        if len(r):
            shapely.prepare(geom)
            out[r, q] = shapely.contains_xy(geom, (self.x0 + (q + 0.5) * self.c) / sx,
                                            (self.y0 + (r + 0.5) * self.c) / sy)
        return out > 0

    def band(self, lo, hi):
        m = self.tissue.copy()
        if lo is not None:
            m &= self.d >= lo
        if hi is not None:
            m &= self.d < hi
        return Band(self, m)


class Band:
    """A region that is a mask on an EdgeMap's grid: the tissue at some distances from the front."""

    def __init__(self, em, mask):
        self.em, self.mask = em, mask

    def area_mm2(self, box=None):
        """Its area in mm²; with `box` (level-0 x, y, w, h), of the part inside it."""
        e, m = self.em, self.mask
        if box is not None:
            (sx, sy), (x, y, w, h) = e.xy, box
            cx = (e.x0 + (np.arange(m.shape[1]) + 0.5) * e.c) / sx
            cy = (e.y0 + (np.arange(m.shape[0]) + 0.5) * e.c) / sy
            m = m & ((cy >= y) & (cy < y + h))[:, None] & ((cx >= x) & (cx < x + w))[None, :]
        return float(np.count_nonzero(m)) * e.c ** 2 / 1e6

    def contains(self, x, y):
        """Which points (level-0 px) are in it."""
        e, m = self.em, self.mask
        c = np.floor((np.asarray(x, np.float64) * e.xy[0] - e.x0) / e.c).astype(np.int64)
        r = np.floor((np.asarray(y, np.float64) * e.xy[1] - e.y0) / e.c).astype(np.int64)
        ok = (r >= 0) & (c >= 0) & (r < m.shape[0]) & (c < m.shape[1])
        out = np.zeros(len(c), bool)
        out[ok] = m[r[ok], c[ok]]
        return out

    def grid(self, px, shape):
        """Which cells of a map's grid (`px` level-0 px per cell) have their center in it."""
        out = np.zeros(shape, bool)
        x = (np.arange(shape[1]) + 0.5) * px
        rows = max(1, CHUNK // max(1, shape[1]))
        for r0 in range(0, shape[0], rows):
            y = (np.arange(r0, min(shape[0], r0 + rows)) + 0.5) * px
            gx, gy = np.meshgrid(x, y)
            out[r0:r0 + len(y)] = self.contains(gx.ravel(), gy.ravel()).reshape(gx.shape)
        return out

    def outline(self):
        """Its outline to show on the slide: polygons in level-0 px (rings only, holes as their own)."""
        e = self.em
        found, _ = cv2.findContours(self.mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        out = []
        for cnt in found:
            p = cv2.approxPolyDP(cnt, 0.75, True).reshape(-1, 2).astype(np.float64)
            if len(p) < 3:
                continue
            out.append(shapely.Polygon(np.column_stack(((e.x0 + (p[:, 0] + 0.5) * e.c) / e.xy[0],
                                                        (e.y0 + (p[:, 1] + 0.5) * e.c) / e.xy[1]))))
        return out


def neighbours(x, y, names, cls, source, xy):
    """For each cell of class `source`, the distance in µm to the nearest cell of each other class.

    `x`, `y`: level-0 px; `cls`: each cell's index into `names`; `xy`: pixel size across and down. Returns
    (which cells are `source`, {other class: distances of those cells, inf where the slide has none})."""
    of = np.asarray(names, object)[np.asarray(cls, np.int64)] if len(x) else np.zeros(0, object)
    mine = of == source
    pts = np.column_stack((np.asarray(x, np.float64) * xy[0], np.asarray(y, np.float64) * xy[1]))
    out = {}
    for name in dict.fromkeys(names):
        if name == source:
            continue
        them = of == name
        if them.any() and mine.any():
            out[name], _ = cKDTree(pts[them]).query(pts[mine], workers=-1)
        else:
            out[name] = np.full(int(mine.sum()), np.inf)
    return mine, out
