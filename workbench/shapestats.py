"""Basic numbers about 2D shapes: size, outline, how round or elongated, where.

One place for what the Label tab's table, the Review tab's objects table and the exports show about a shape. A shape is a
shapely geometry in slide pixels (an annotation, or an analysis object's outline); `compute` returns each number for
many shapes at once (NumPy arrays, in slide pixels), `scale` turns them into µm with the slide's pixel size.

The numbers (all from the outline; holes count as holes):
  area, perim (outline length, holes' outlines included), circ (circularity, 4π·area ÷ perimeter²: 1 for a circle, less
  for ragged or long shapes), solidity (area ÷ the convex hull's area: less for notched or branched shapes),
  length and width (the long and short sides of the smallest rectangle, at any angle, that holds the shape), aspect
  (length ÷ width), feret (the longest distance across: the longest straight line between two points of the outline),
  eqdiam (the diameter of a circle with the same area), holes (how many), cx and cy (the centroid)."""

import math
from collections import namedtuple

import numpy as np
import shapely

Stat = namedtuple("Stat", "key name head kind tip")
# kind: "area" (px² or µm²), "len" (px or µm), "pos" (a position: px or µm), "ratio", "count"
STATS = (
    Stat("area", "Area", "AREA", "area", "Area of the shape, holes left out"),
    Stat("perim", "Perimeter", "PERIM", "len", "Outline length, the outlines of any holes included"),
    Stat("circ", "Circularity", "CIRC", "ratio", "4π × area ÷ perimeter²: 1 for a circle, less for ragged or long shapes"),
    Stat("solidity", "Solidity", "SOLIDITY", "ratio", "Area ÷ convex hull area: less for notched or branched shapes"),
    Stat("aspect", "Aspect ratio", "ASPECT", "ratio", "Length ÷ width, from the smallest rectangle that holds the shape"),
    Stat("length", "Length", "LENGTH", "len", "Long side of the smallest rectangle that holds the shape"),
    Stat("width", "Width", "WIDTH", "len", "Short side of the smallest rectangle that holds the shape"),
    Stat("feret", "Max Feret diameter", "FERET", "len", "The longest distance across the shape"),
    Stat("eqdiam", "Equivalent diameter", "EQ DIAM", "len", "Diameter of the circle with the same area"),
    Stat("holes", "Holes", "HOLES", "count", "Number of holes"),
    Stat("cx", "Centroid X", "X", "pos", "Centroid, from the slide's left edge"),
    Stat("cy", "Centroid Y", "Y", "pos", "Centroid, from the slide's top edge"),
)
BY_KEY = {s.key: s for s in STATS}
KEYS = tuple(s.key for s in STATS)
DEFAULT = ("area", "perim")             # what the Label tab's table shows until the user chooses


def compute(geoms, keys=KEYS, cache=None):
    """The numbers in `keys` for each shape in `geoms` (shapely geometries, slide px): {key: float array}, areas in
    px², lengths and positions in px. `cache` (a dict kept by the caller): the Feret diameters already worked out,
    by geometry, the one number that takes a loop."""
    g = np.empty(len(geoms), dtype=object)
    g[:] = list(geoms)
    n = len(g)
    want = set(keys)
    out = {k: np.zeros(n) for k in want}
    if n == 0:
        return out
    area = shapely.area(g)
    perim = shapely.length(g)
    if "area" in want:
        out["area"] = area
    if "perim" in want:
        out["perim"] = perim
    if "eqdiam" in want:
        out["eqdiam"] = np.sqrt(4 * area / math.pi)
    if "circ" in want:
        with np.errstate(divide="ignore", invalid="ignore"):
            out["circ"] = np.where(perim > 0, np.minimum(1.0, 4 * math.pi * area / (perim * perim)), 0.0)
    if want & {"cx", "cy"}:
        c = shapely.centroid(g)
        out["cx"], out["cy"] = shapely.get_x(c), shapely.get_y(c)
    if want & {"solidity", "feret"}:
        hull = shapely.convex_hull(g)
        if "solidity" in want:
            ha = shapely.area(hull)
            with np.errstate(divide="ignore", invalid="ignore"):
                out["solidity"] = np.where(ha > 0, np.minimum(1.0, area / ha), 0.0)
        if "feret" in want:
            out["feret"] = _feret(g, hull, cache)
    if want & {"length", "width", "aspect"}:
        length, width = _rectangle(g)
        if "length" in want:
            out["length"] = length
        if "width" in want:
            out["width"] = width
        if "aspect" in want:
            with np.errstate(divide="ignore", invalid="ignore"):
                out["aspect"] = np.where(width > 0, length / width, np.nan)
    if "holes" in want:
        parts, idx = shapely.get_parts(g, return_index=True)
        rings = shapely.get_num_interior_rings(parts)
        out["holes"] = np.bincount(idx, weights=rings, minlength=n).astype(float)
    return out


def _rectangle(g):
    """The long and short sides of each shape's smallest rotated bounding rectangle."""
    n = len(g)
    length, width = np.zeros(n), np.zeros(n)
    # GEOS can set FE_INVALID for degenerate components. The coordinate
    # count below already handles points and lines without a rectangle.
    with np.errstate(invalid="ignore"):
        rect = shapely.minimum_rotated_rectangle(g)
    xy, idx = shapely.get_coordinates(rect, return_index=True)
    counts = np.bincount(idx, minlength=n)
    ok = counts == 5                                  # (a point or a line has no rectangle)
    if ok.any():
        start = (np.cumsum(counts) - counts)[ok]
        p0, p1, p2 = xy[start], xy[start + 1], xy[start + 2]
        s1, s2 = np.hypot(*(p1 - p0).T), np.hypot(*(p2 - p1).T)
        length[ok], width[ok] = np.maximum(s1, s2), np.minimum(s1, s2)
    return length, width


def _feret(g, hull, cache):
    """The longest distance between two points of each shape: the farthest two corners of its convex hull."""
    n = len(g)
    out = np.zeros(n)
    todo = []
    for i in range(n):
        hit = cache.get(id(g[i])) if cache is not None else None
        if hit is not None and hit[0] is g[i]:
            out[i] = hit[1]
        else:
            todo.append(i)
    if todo:
        sub = hull[todo]
        xy, idx = shapely.get_coordinates(sub, return_index=True)
        counts = np.bincount(idx, minlength=len(todo))
        start = np.cumsum(counts) - counts
        for j, i in enumerate(todo):
            p = xy[start[j]:start[j] + counts[j]]
            v = 0.0
            if len(p) >= 2:
                d = p[:, None, :] - p[None, :, :]
                v = float(np.sqrt((d * d).sum(-1).max()))
            out[i] = v
            if cache is not None:
                cache[id(g[i])] = (g[i], v)
    return out


# ---------------------------------------------------------------- showing them
def scale(stat, mpp):
    """What to multiply a number in slide pixels by to show it: µm (µm²) with a pixel size, else 1 (px)."""
    if not mpp:
        return 1.0
    return {"area": mpp * mpp, "len": mpp, "pos": mpp}.get(stat.kind, 1.0)


def unit(stat, um):
    """The unit shown after a heading ("µm²", "µm", "px²", "px", or none)."""
    return {"area": "µm²" if um else "px²", "len": "µm" if um else "px", "pos": "µm" if um else "px"}.get(stat.kind, "")


def head(stat, um):
    u = unit(stat, um)
    return f"{stat.head} {u}" if u else stat.head


def text(stat, v, um):
    """A number (already in µm or px) as the tables show it."""
    if v is None or not np.isfinite(v):
        return "—"
    if stat.kind == "count":
        return f"{int(round(v))}"
    if stat.kind == "ratio":
        return f"{v:.2f}" if stat.key == "aspect" else f"{v:.3f}"
    if not um and stat.kind != "pos":
        return f"{v:,.0f}"
    return f"{v:,.1f}" if abs(v) >= 1 or stat.kind == "pos" else f"{v:.2f}"
