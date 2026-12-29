"""The annotations in the viewer: a QGraphicsItem that draws every layer's shapes (filled meshes on the GPU,
outlines, the selection), and geom_path, a shape as a QPainterPath."""

import math
import time

import shapely

from PySide6.QtCore import QPointF, QRectF, QTimer, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPolygonF, QTransform
from PySide6.QtWidgets import QGraphicsItem

from . import annomesh, annotations as anno


def geom_path(g):
    """Shapely polygon(s) -> QPainterPath in slide pixels. Odd-even filling makes holes empty and
    islands inside holes filled again."""
    path = QPainterPath()
    path.setFillRule(Qt.OddEvenFill)
    if g is None or g.is_empty:
        return path
    for poly in (g.geoms if g.geom_type == "MultiPolygon" else (g,)):
        for ring in (poly.exterior, *poly.interiors):
            path.addPolygon(QPolygonF([QPointF(x, y) for x, y in ring.coords]))
    return path


def thin_outline(painter, paths, dark, light, width=3.0, light_width=1.0, dash=(5, 5)):
    """`paths` outlined the selection's way: a `dark` line about `width` device px wide with `light` dashes over
    it (`dash`: on, off in px; None: solid). Drawn with 1-px pens only, the dark line and the dashes as 1-px
    lines side by side: Qt draws those with its quick line drawer, while any wider pen goes through its path
    stroker, 50-100x slower on long outlines (a big wand shape's took 0.1-0.2 s a frame and froze the window
    while it was being cut)."""
    def offsets(w):
        o = max(0.0, (w - 1) / 2)
        return [(0, 0)] if o < 0.05 else [(0, 0), (-o, 0), (o, 0), (0, -o), (0, o)]
    base = painter.worldTransform()
    painter.setBrush(Qt.NoBrush)
    for col, w, pattern in ((dark, width, None), (light, light_width, dash)):
        pen = QPen(col, 1, Qt.CustomDashLine if pattern else Qt.SolidLine, Qt.FlatCap, Qt.RoundJoin)
        if pattern:
            pen.setDashPattern(list(pattern))
        pen.setCosmetic(True)
        painter.setPen(pen)
        for dx, dy in offsets(w):
            painter.setWorldTransform(base * QTransform.fromTranslate(dx, dy))
            for p in paths:
                painter.drawPath(p)
    painter.setWorldTransform(base)


class AnnotationItem(QGraphicsItem):
    """The open slide's annotation layers: each shown layer's region, lightly filled and outlined in
    the layer's color, plus a dashed outline around the annotations selected in the Label tab.

    With the GPU slide layer drawing, the layers are drawn there, as triangles and outline segments
    (annomesh.py), in the same frame as the slide tiles; this item only sends them when they change and
    draws the dashed selection outline. Without it (CPU fallback), they are drawn as below.

    Drawing outlines afresh every frame is too slow on a weak laptop (300 shapes: 40 ms with
    smoothing). So annotations are painted into transparent 512-pixel image tiles, the way slide
    tiles are cached: a frame only copies the tiles in view, panning reuses them, tiles with no
    annotation are skipped entirely, and a tile is repainted only when its layers change.

    Tiles are painted at the zoom they will be shown at. While zooming, the tiles already painted are
    stretched (up to twice or half their size) and repainted sharp once the view stops. The tiles for a
    new zoom are painted a few per frame and shown only when the whole view has them, so no tile is
    ever missing (the way web maps keep the old zoom's tiles until the new ones are in), and every tile
    edge is placed on a whole screen pixel shared with its neighbor, so stretched tiles leave no seams.
    Only the shapes that touch a tile are drawn into it (found with a spatial index), simplified to
    about half a screen pixel."""
    FILL_ALPHA = 56
    LINE_W = 1.6
    TILE = 512                     # device pixels
    MAX_TILES = 72                 # painted (non-empty) tiles kept, about 72 MB
    NEW_PER_FRAME = 6              # tiles painted per frame while moving; the rest the next frames

    def __init__(self, tile_item):
        super().__init__()
        self.tile_item = tile_item            # to know whether the view is moving
        self.setFlag(QGraphicsItem.ItemUsesExtendedStyleOption, True)   # exposedRect = the part in view
        self.doc = None
        self.rect = QRectF()
        self.fill = True                      # shading inside the shapes (the left toolbar's right-click)
        self.highlight = []                   # shapes selected in the Label tab
        self._hl_paths = []
        self.drag_offset = QPointF(0, 0)      # Select tool: the selection being dragged (outline moves with it)
        self._parts = {}                      # (layer id, version, band) -> (STRtree, [QPainterPath])
        self._tiles = {}                      # (zs, state, col, row) -> QImage or None (empty), oldest first
        self._zs = None                       # zoom (device px per slide px) the tiles are painted at
        self._more = QTimer(singleShot=True, interval=0, timeout=self.update)
        self.stats = {}
        self.meshes = annomesh.MeshCache()    # the layers as triangles, for the GPU layer
        self._gpu_state = None                # what the GPU layer was last sent

    def _gpu(self):
        g = getattr(self.tile_item, "gpu", None)
        return g if g is not None and g.ok else None

    def set_doc(self, doc):
        self.doc = doc
        self._parts.clear()
        self._tiles.clear()
        self._zs = None
        self._gpu_state = None
        g = getattr(self.tile_item, "gpu", None)
        if g is not None:
            g.set_annotations(None)                # the next paint sends the new slide's layers
        self.set_highlight([])
        self.update()

    def _sync_gpu(self, gpu, layers):
        """Send the layers to the GPU layer if they changed since last time."""
        state = self._state() if self.doc is not None else ()
        if state != self._gpu_state:
            t0 = time.perf_counter()
            fills, lines = self.meshes.build(layers)
            gpu.set_annotations(fills, lines)
            self._gpu_state = state
            self.stats["mesh_ms"] = (time.perf_counter() - t0) * 1000

    def set_rect(self, rect):
        self.prepareGeometryChange()
        self.rect = QRectF(rect)

    def set_highlight(self, geoms):
        self.highlight = list(geoms)
        self._hl_paths = [geom_path(g) for g in self.highlight]
        self.update()

    def boundingRect(self):
        return self.rect

    def _state(self):
        """Everything that changes how the tiles look (except the zoom)."""
        return (self.fill,) + tuple((id(l), l.version, l.color) for l in self.doc.layers if l.shown and l.annos)

    def _layer_parts(self, layer, band):
        """The layer's region split into separate polygons, simplified for the zoom band, with a
        spatial index so a tile finds the few that touch it."""
        key = (id(layer), layer.version, band)
        got = self._parts.get(key)
        if got is None:
            g = layer.region()
            if band is not None and not g.is_empty:
                g = anno.polygonal(shapely.simplify(g, 2.0 ** band, preserve_topology=True))
            polys = [] if g.is_empty else list(g.geoms) if g.geom_type == "MultiPolygon" else [g]
            got = (shapely.STRtree(polys) if polys else None, [geom_path(p) for p in polys])
            if len(self._parts) > 32:
                self._parts = {k: v for k, v in self._parts.items() if k[1] == layer.version or k[0] != id(layer)}
                if len(self._parts) > 32:
                    self._parts.clear()
            self._parts[key] = got
        return got

    def _paint_tile(self, zs, state, col, row, layers):
        span = self.TILE / zs                                   # tile size in slide px
        x0, y0 = col * span, row * span
        q = shapely.box(x0, y0, x0 + span, y0 + span)
        tol = 0.5 / zs
        band = int(math.floor(math.log2(tol))) if tol >= 1.0 else None
        img = None
        p = None
        for layer in layers:
            tree, paths = self._layer_parts(layer, band)
            if tree is None:
                continue
            hits = tree.query(q, predicate="intersects")
            if len(hits) == 0:
                continue
            if img is None:
                img = QImage(self.TILE, self.TILE, QImage.Format_ARGB32_Premultiplied)
                img.fill(Qt.transparent)
                p = QPainter(img)
                p.setRenderHint(QPainter.Antialiasing)
                p.scale(zs, zs)
                p.translate(-x0, -y0)
            c = QColor(layer.color)
            fill = QColor(c)
            fill.setAlpha(self.FILL_ALPHA)
            pen = QPen(c, self.LINE_W)
            pen.setCosmetic(True)
            pen.setJoinStyle(Qt.RoundJoin)
            p.setPen(pen)
            p.setBrush(fill if self.fill else Qt.NoBrush)
            for i in sorted(hits.tolist()):
                p.drawPath(paths[i])
        if p is not None:
            p.end()
        return img

    def paint(self, painter, option, widget=None):
        doc = self.doc
        if doc is None:
            return
        t0 = time.perf_counter()
        layers = [l for l in doc.layers if l.shown and l.annos]
        gpu = self._gpu()
        if gpu is not None:                           # drawn by the GPU layer: send changes, draw the selection
            self._sync_gpu(gpu, layers)
            self._draw_highlight(painter)
            self.stats = {"ms": (time.perf_counter() - t0) * 1000, "tiles": 0, "painted": 0, "gpu": True,
                          "mesh_ms": self.stats.get("mesh_ms", 0.0)}
            return
        self._gpu_state = None
        if not layers and not self._hl_paths:
            self.stats = {"ms": 0.0, "tiles": 0, "painted": 0}
            return
        world = painter.worldTransform()
        dpr = widget.devicePixelRatioF() if widget is not None else 1.0
        exact = world.m11() * dpr
        moving = self.tile_item.moving
        state = self._state()
        ex = option.exposedRect.intersected(self.rect)
        # the zoom the tiles should be painted at: the current one when still; while moving, keep the
        # painted zoom (stretched) as long as it is within 2x
        want = exact if (self._zs is None or not moving or not (0.5 < exact / self._zs < 2.0)) else self._zs
        budget = [self.NEW_PER_FRAME if moving else 1 << 30]
        painted = [0]

        def cells_of(zs):
            span = self.TILE / zs
            c0, c1 = int(max(0, ex.left()) // span), int(max(0, ex.right()) // span)
            r0, r1 = int(max(0, ex.top()) // span), int(max(0, ex.bottom()) // span)
            return span, [(col, row) for row in range(r0, r1 + 1) for col in range(c0, c1 + 1)]

        def tile(zs, col, row):
            """(found, image or None): the cached tile, else painted now if the frame's budget allows."""
            key = (zs, state, col, row)
            if key in self._tiles:
                img = self._tiles.pop(key)                     # move to the newest end
                self._tiles[key] = img
                return True, img
            if budget[0] <= 0:
                return False, None
            budget[0] -= 1
            painted[0] += 1
            img = self._paint_tile(zs, state, col, row, layers) if layers else None
            self._tiles[key] = img
            return True, img

        deferred = False
        if self._zs is None or not moving:
            self._zs = want                            # still: every tile is painted now, at the exact zoom
        zs = self._zs
        span, cells = cells_of(zs)
        painter.save()
        painter.setRenderHint(QPainter.SmoothPixmapTransform, False)    # 1:1 when still
        painter.resetTransform()                                        # draw on whole screen pixels
        if dpr != 1.0:
            painter.scale(1.0 / dpr, 1.0 / dpr)

        def edge_x(col):                               # a tile edge, in screen pixels: shared by both neighbors
            return round(world.map(QPointF(col * span, 0)).x() * dpr)

        def edge_y(row):
            return round(world.map(QPointF(0, row * span)).y() * dpr)

        drawn = 0
        for col, row in cells:
            found, img = tile(zs, col, row)
            if not found:
                deferred = True
                continue
            if img is not None:
                x0, x1, y0, y1 = edge_x(col), edge_x(col + 1), edge_y(row), edge_y(row + 1)
                painter.drawImage(QRectF(x0, y0, x1 - x0, y1 - y0), img, QRectF(img.rect()))
                drawn += 1
        painter.restore()
        if want != zs:
            # moving past 2x: the new zoom's tiles are painted with what is left of this frame's budget
            # and shown only once the whole view has them, so a tile is never missing in between
            _span, new_cells = cells_of(want)
            if all(tile(want, c, r)[0] for c, r in new_cells):
                self._zs = want
            deferred = True                            # another frame: show them, or paint more
        # forget tiles beyond the budget (empty ones cost nothing but are capped too)
        filled = [k for k, v in self._tiles.items() if v is not None]
        if len(filled) > self.MAX_TILES:
            for k in filled[:len(filled) - self.MAX_TILES]:
                del self._tiles[k]
        if len(self._tiles) > 4096:
            for k in list(self._tiles)[:len(self._tiles) - 4096]:
                del self._tiles[k]
        if deferred:
            self._more.start()
        self._draw_highlight(painter, moving)
        self.stats = {"ms": (time.perf_counter() - t0) * 1000, "tiles": drawn, "painted": painted[0],
                      "zs": zs, "stretched": abs(exact / zs - 1.0) > 1e-6, "waiting": deferred}

    def _draw_highlight(self, painter, moving=None):
        """The dashed outline round the selected annotations (it follows a drag)."""
        if not self._hl_paths:
            return
        if moving is None:
            moving = self.tile_item.moving
        painter.setRenderHint(QPainter.Antialiasing, not moving)
        painter.save()
        painter.translate(self.drag_offset)
        thin_outline(painter, self._hl_paths, QColor(0, 0, 0, 160), QColor(255, 255, 255), 3.4, 1.6, (6, 3))
        painter.restore()
