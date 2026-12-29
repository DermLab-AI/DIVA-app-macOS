"""Annotation layers as triangles and line segments, for the GPU layer (gpu.py) to draw.

Each shown layer's region (its shapes merged, holes included) is split into triangles for the
fill and into straight segments for the outline. The GPU then draws every layer in the same frame as the
slide tiles: no image tiles, so nothing is stretched, rounded or missing while zooming, and panning or
zooming costs the CPU nothing.

Splitting into triangles (Shapely's constrained Delaunay triangulation, which keeps holes) is the only
real work, and it happens when a layer changes, not per frame. It is done per separate polygon of the
region and remembered by the polygon's exact shape, so after an edit only the polygons that changed are
split again (drawing one more shape on a slide with hundreds re-splits just the one it touches).
"""
import numpy as np
import shapely

from PySide6.QtGui import QColor

FILL_ALPHA = 56 / 255          # the fill's opacity (the outline is opaque), as the CPU drawing
PART_CACHE = 20000             # polygons whose triangles are remembered


def _tris(poly):
    """float32 (k, 3, 2): the triangles of one polygon (holes left open)."""
    parts = shapely.get_parts(shapely.constrained_delaunay_triangles(poly))
    if not len(parts):
        return np.zeros((0, 3, 2), np.float32)
    return shapely.get_coordinates(parts).reshape(-1, 4, 2)[:, :3].astype(np.float32)


def _segments(polys):
    """float32 (m, 4): every edge of every ring (outer edges and holes), as x0, y0, x1, y1."""
    if not len(polys):
        return np.zeros((0, 4), np.float32)
    rings = shapely.get_rings(polys)
    xy, ring = shapely.get_coordinates(rings, return_index=True)
    same = ring[:-1] == ring[1:]
    return np.hstack([xy[:-1][same], xy[1:][same]]).astype(np.float32)


class MeshCache:
    """Triangles and outline segments of annotation layers, kept until a layer changes."""

    def __init__(self):
        self._parts = {}       # polygon (WKB) -> its triangles
        self._layers = {}      # (id(layer), version) -> (triangles (k, 3, 2), segments (m, 4))
        self.split = 0         # polygons split into triangles so far (tests: only changed ones are)

    def part(self, poly):
        # the same polygon can come back from merging with its corners in another order: compare it in
        # a standard order (normalize), so an unchanged polygon is found again
        key = shapely.to_wkb(shapely.normalize(poly))
        t = self._parts.get(key)
        if t is None:
            t = self._parts[key] = _tris(poly)
            self.split += 1
            if len(self._parts) > PART_CACHE:
                self._parts.clear()
        return t

    def layer(self, layer):
        key = (id(layer), layer.version)
        got = self._layers.get(key)
        if got is None:
            g = layer.region()
            polys = [] if g.is_empty else list(shapely.get_parts(g))
            tris = [self.part(p) for p in polys]
            got = (np.concatenate(tris) if tris else np.zeros((0, 3, 2), np.float32), _segments(polys))
            self._layers = {k: v for k, v in self._layers.items() if k[0] != id(layer)}   # its older versions
            self._layers[key] = got
        return got

    def build(self, layers):
        """The fills and outlines of `layers` (bottom first) for gpu.GpuSlideLayer.set_annotations:
        (float32 (n, 6) fill vertices: x, y, premultiplied r, g, b, a; float32 (m, 8) outline segments:
        x0, y0, x1, y1, r, g, b, a)."""
        fills, lines = [], []
        for layer in layers:
            tris, segs = self.layer(layer)
            c = QColor(layer.color)
            r, g, b = c.redF(), c.greenF(), c.blueF()
            if len(tris):
                v = np.empty((len(tris) * 3, 6), np.float32)
                v[:, :2] = tris.reshape(-1, 2)
                v[:, 2:] = (r * FILL_ALPHA, g * FILL_ALPHA, b * FILL_ALPHA, FILL_ALPHA)
                fills.append(v)
            if len(segs):
                s = np.empty((len(segs), 8), np.float32)
                s[:, :4] = segs
                s[:, 4:] = (r, g, b, 1.0)
                lines.append(s)
        return (np.concatenate(fills) if fills else np.zeros((0, 6), np.float32),
                np.concatenate(lines) if lines else np.zeros((0, 8), np.float32))
