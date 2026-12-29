"""Registered slides side by side (Open registered slides): the slides of one alignment shown as panes of the one
viewer, locked together.

One pane is active: the viewer itself (its QGraphicsView: annotations, tools, Live Preview) covers only that pane.
The others are drawn by the same GPU layer in the same frame (gpu.GpuSlideLayer), each with its own slide, and follow
the active pane: every frame, the active pane's center is mapped through the alignment, and the local turn, scale and
shear there (from two more points a quarter of the pane away) give the follower a plain affine transform. The center
is exact; the edges can be off by the tissue's local warp (a few µm). Magnification is matched in µm, because the
alignment maps level-0 pixels of one slide onto the other's.

Layout: 2 or 3 panes side by side, 4 or more in rows of up to 4 (2x2 for 4, 3 across for 5-6). Each slide keeps its
own tab; closing one takes it out, and the others stay side by side while there are two or more."""
import math

import numpy as np
from PySide6.QtCore import QPointF, QRect, QRectF
from PySide6.QtGui import QTransform

from .align import PointMap

MIN_STEP_UM = 16.0          # the turn and scale are measured over at least this distance on the slide


def grid(n):
    """(columns, rows) for n panes."""
    if n <= 3:
        return max(1, n), 1
    rows = 2 if n <= 8 else 3
    return math.ceil(n / rows), rows


def pane_rects(n, w, h):
    """The panes' rectangles (QRect, widget px) in a w x h area, row by row, left to right."""
    cols, rows = grid(n)
    xs = [round(w * c / cols) for c in range(cols + 1)]
    ys = [round(h * r / rows) for r in range(rows + 1)]
    out = []
    for k in range(n):
        r, c = divmod(k, cols)
        out.append(QRect(xs[c], ys[r], xs[c + 1] - xs[c], ys[r + 1] - ys[r]))
    return out


def bottom_left(n):
    """The index of the bottom-left pane (where the scale bar goes)."""
    cols, rows = grid(n)
    return min(n - 1, (rows - 1) * cols)


class LinkGroup:
    """The slides of one alignment open together. `slides`: the viewer's slide objects in the alignment's order
    (the reference first); `data`: the alignment's arrays (align.AlignStore.data)."""

    def __init__(self, a, data, slides):
        self.a, self.data, self.slides = a, data, list(slides)
        self.order = list(range(len(self.slides)))   # each pane's slide's index in the alignment (0: reference)
        self.id = a["id"]
        self.active = 0                 # the active pane's index
        self.cursor = None              # (pane index, slide point) under the mouse, for the crosshair
        self.points = PointMap(data)

    def index(self, slide):
        for i, s in enumerate(self.slides):
            if s is slide:
                return i
        return None

    def remove(self, slide):
        """Take a slide out (its tab was closed); the others keep their panes, in order."""
        k = self.index(slide)
        if k is None:
            return
        del self.slides[k], self.order[k]
        if self.active > k or self.active >= len(self.slides):
            self.active = max(0, self.active - 1)
        self.cursor = None

    # ---- mapping between slides (level-0 px)
    def map(self, i, j, xy):
        """Points (n, 2) of pane i's slide on pane j's."""
        return self.points.map(self.order[i], self.order[j], xy)

    def map_point(self, i, j, p):
        q = self.map(i, j, [(p.x(), p.y())])[0]
        return QPointF(float(q[0]), float(q[1]))

    def follow(self, i, j, centre, scale, pane_centre, reach):
        """Pane j's transform (QTransform: slide j px -> widget px) when the active pane i shows slide point `centre`
        at its middle at `scale` widget px per slide px. `pane_centre`: pane j's middle (widget px); `reach`: how far
        (slide i px) the turn and scale are measured. None if the mapping folds there."""
        mpp = getattr(self.slides[i], "mpp", None) or 0.25
        d = max(reach, MIN_STEP_UM / mpp)
        c = np.array([centre.x(), centre.y()])
        q = self.map(i, j, [c, c + (d, 0), c + (0, d)])
        J = np.column_stack([(q[1] - q[0]) / d, (q[2] - q[0]) / d])      # slide i offsets -> slide j offsets
        det = float(np.linalg.det(J))
        if not np.isfinite(det) or abs(det) < 1e-9:
            return None
        L = scale * np.linalg.inv(J)                                     # slide j offsets -> widget px
        t = np.array([pane_centre.x(), pane_centre.y()]) - L @ q[0]
        return QTransform(L[0, 0], L[1, 0], L[0, 1], L[1, 1], t[0], t[1])


def scale_of(t):
    """Widget px per slide px of a transform (its area's square root; any turn left out)."""
    return math.sqrt(abs(t.m11() * t.m22() - t.m12() * t.m21()))


def visible(t, w, h, slide_w, slide_h):
    """The part of the slide (QRectF, slide px) a pane w x h shows through transform t (slide px -> pane px), or an
    empty rect."""
    inv, ok = t.inverted()
    if not ok:
        return QRectF()
    pts = [inv.map(QPointF(x, y)) for x, y in ((0, 0), (w, 0), (0, h), (w, h))]
    xs, ys = [p.x() for p in pts], [p.y() for p in pts]
    r = QRectF(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))
    return r.intersected(QRectF(0, 0, slide_w, slide_h))
