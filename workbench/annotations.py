"""Annotation layers: shapes drawn on a slide, kept in a SQLite database, usable as masks.

A slide's annotations are grouped in layers (Tumor, Stroma, ...). Each annotation is a shape in
full-resolution slide pixels: a polygon, or several, holes included (a ring is one shape with a hole). A
layer's region is all its shapes merged. Cutting (Alt with a drawing tool or the wand) changes the shapes
themselves (`AnnotationDoc.cut`). Shapes have no sign: older "negative" shapes are turned into holes in
their layer's other shapes when the database is opened (and when an old GeoJSON export is read), so
every layer covers exactly what it covered before.

Storage (AnnotationStore): one SQLite database for all slides, in WAL mode so a reader (the trainer,
later) sees a consistent snapshot while DIVA keeps writing; the writing happens on a background
thread, so the interface never waits for the disk. Each annotation is one row holding its
shape as Shapely WKB (well-known binary). Every save raises one dataset version number; rows record
the version they were created, changed and deleted at, and deleting only marks a row. So "what
changed since version N" is one query, and nothing a reader is using disappears under it.
GeoJSON is for taking annotations out of DIVA (`to_geojson`, QuPath can import it) and bringing them in
(`read_geojson`, DIVA's files or QuPath's).

Masks: `rasterize` turns a region into a 0/1 mask for any part of the slide at any downsample;
`label_map` combines layers into one class map, where pixels no layer covers are IGNORE (unknown,
not background); `patch_table` lists training patches and how much of each every layer covers.
Nothing here uses Qt, so training code and a future web server can import it.
"""
import hashlib
import json
import math
import os
import queue
import sqlite3
import threading
import time
import weakref
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import shapely

from . import history
from . import sessionlog
from shapely import affinity
from shapely.geometry import MultiPolygon, Point, Polygon, box, mapping, shape

from .branding import APP_NAME

SCHEMA_VERSION = 2       # 2: no negative shapes (cut into their layers' shapes when the database is opened)
OLD_DEFAULT_LAYERS = (("Tumor", "#e0524f"), ("Stroma", "#66bb6a"), ("Necrosis", "#f0a030"))   # before 2026-11-22
START_LAYERS = ()         # a new slide's layers: none (drawing with no layer makes one). Older check suites, written
                          # when slides started with Tumor, Stroma and Necrosis, set it back to those.
# new layers take these in turn: green, blue, orange, cyan, red, purple, then pink and gold
LAYER_COLORS = ["#66bb6a", "#5aa0e6", "#f0a030", "#4fc3c8", "#e0524f", "#b07ce8", "#e86fa8", "#c9b458"]
EMPTY = Polygon()
IGNORE = 255                 # label-map value for pixels no layer covers: unknown, left out of training


# ---------------------------------------------------------------- shapes
def edge_near(geom, x, y, tol):
    """Which outer outline of a shape passes within `tol` of (x, y): (part index, distance), or None."""
    pt = shapely.Point(x, y)
    best = None
    for i, poly in enumerate(getattr(geom, "geoms", [geom])):
        d = poly.exterior.distance(pt)
        if d <= tol and (best is None or d < best[1]):
            best = (i, d)
    return best


def reshape_outline(geom, path, tol):
    """The shape with part of its outline redrawn (the freehand tool started on its edge): `path` (slide points)
    runs from one point of an outer outline to another, both within `tol` of it; the stretch of outline between
    them is replaced by the path. Of the two stretches it could replace, the one giving the bigger shape is
    taken (a bulge drawn outward adds to the shape, a dent drawn inward takes from it, whichever side of the
    outline is the short one). Holes stay where the new outline still holds them; other parts stay as they are.
    Returns the new geometry, or None when the path doesn't start and end on the same outline, or its ends are
    too close together to tell what to replace (then it is an ordinary new shape)."""
    from shapely.ops import substring
    if len(path) < 2:
        return None
    parts = list(getattr(geom, "geoms", [geom]))
    hit = edge_near(geom, path[0][0], path[0][1], tol)
    if hit is None:
        return None
    k = hit[0]
    poly = parts[k]
    ring = shapely.LineString(poly.exterior.coords)
    s, e = shapely.Point(path[0]), shapely.Point(path[-1])
    if ring.distance(e) > tol:
        return None
    L = ring.length
    a, b = ring.project(s), ring.project(e)
    gap = abs(a - b)
    if min(gap, L - gap) < 3 * tol:
        return None

    def forward(d1, d2):                         # along the outline from d1 to d2, the way it runs (wrapping)
        if d1 <= d2:
            return list(substring(ring, d1, d2).coords)
        return list(substring(ring, d1, L).coords) + list(substring(ring, 0, d2).coords)[1:]

    mid = [tuple(p) for p in path[1:-1]]
    pa, pb = ring.interpolate(a).coords[0], ring.interpolate(b).coords[0]
    drawn = [pa] + mid + [pb]                    # the path, its ends put on the outline
    best = None
    for back in (forward(b, a), forward(a, b)[::-1]):      # back from the path's end to its start, either way
        cand = polygonal(shapely.make_valid(shapely.Polygon(drawn + back[1:])))
        if not cand.is_empty and (best is None or cand.area > best.area):
            best = cand
    if best is None:
        return None
    if poly.interiors:
        best = polygonal(best.difference(shapely.union_all([shapely.Polygon(h) for h in poly.interiors])))
    others = [p for i, p in enumerate(parts) if i != k]
    return polygonal(shapely.union_all([best] + others)) if others else best


def offset(geom, d, kind="polygon", tol=0.0):
    """The shape with its outline moved outward by `d` (slide px; negative: inward), the same distance
    everywhere: a dilation / erosion. Holes shrink as it grows and widen as it shrinks; contracting can split
    a shape or remove it (EMPTY). A rectangle keeps square corners; other shapes get round ones. `tol`: the
    result is simplified by this much (round corners would add many points)."""
    if d == 0:
        return geom
    g = polygonal(geom.buffer(d, quad_segs=8, join_style="mitre" if kind == "rectangle" else "round",
                              mitre_limit=10.0))
    if tol > 0 and not g.is_empty:
        g = polygonal(shapely.make_valid(g.simplify(tol)))
    return g


def cut_negatives(shapes, negatives):
    """Older annotations' negative shapes, made into holes: every shape (Annotation) minus all the negatives
    (geometries). A shape the negatives don't touch is returned as it is (the same object); a cut one as a
    new Annotation with the same kind and row id; one cut away completely is left out. The shapes merged
    cover exactly what "shapes minus negatives" covered."""
    neg = polygonal(shapely.union_all(list(negatives))) if len(negatives) else EMPTY
    if neg.is_empty:
        return list(shapes)
    out = []
    for a in shapes:
        if not a.geom.intersects(neg) or a.geom.touches(neg):
            out.append(a)
            continue
        r = polygonal(a.geom.difference(neg))
        if not r.is_empty and r.area > 1e-9 * max(a.geom.area, 1.0):
            out.append(Annotation(r, a.kind, a.id))
    return out


def polygonal(g):
    """Only the area parts of a geometry (drops stray lines and points), as a Polygon or MultiPolygon."""
    if g is None or g.is_empty:
        return EMPTY
    if g.geom_type in ("Polygon", "MultiPolygon"):
        return g
    parts = []
    for p in getattr(g, "geoms", ()):
        q = polygonal(p)
        if not q.is_empty:
            parts.extend(q.geoms if q.geom_type == "MultiPolygon" else [q])
    if not parts:
        return EMPTY
    return parts[0] if len(parts) == 1 else MultiPolygon(parts)


def rectangle(x0, y0, x1, y1):
    return box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


def ellipse(cx, cy, rx, ry, segments=128):
    """An ellipse as a polygon with `segments` corners (smooth on screen at any zoom up to its size)."""
    circle = Point(cx, cy).buffer(1.0, quad_segs=max(4, segments // 4))
    return affinity.scale(circle, abs(rx), abs(ry), origin=(cx, cy))


def polygon(points, simplify=0.0):
    """A shape from an outline (polygon corners or a freehand trace). A self-crossing outline is
    repaired into valid pieces. `simplify` (slide pixels) drops points closer than that to the line."""
    if len(points) < 3:
        return EMPTY
    g = Polygon(points)
    if not g.is_valid:
        g = shapely.make_valid(g)
    g = polygonal(g)
    if simplify > 0 and not g.is_empty:
        g = polygonal(shapely.simplify(g, simplify, preserve_topology=True))
    return g


# ---------------------------------------------------------------- data
class Annotation:
    __slots__ = ("geom", "kind", "id")

    def __init__(self, geom, kind="polygon", id=None):
        self.geom = geom                    # Polygon or MultiPolygon, holes included
        self.kind = kind                    # rectangle, ellipse, polygon, freehand, wand
        self.id = id                        # database row id; None until saved

    @property
    def area(self):
        """Area of this shape alone, in slide pixels²."""
        return self.geom.area


class Layer:
    """One annotation layer. `version` changes whenever its region may have changed (for drawing caches;
    unrelated to the database's dataset version)."""

    def __init__(self, name, color, shown=True, id=None):
        self.name = name
        self.color = color
        self.shown = shown
        self.id = id                        # database row id; None until saved
        self.annos = []
        self.version = 0
        self._region = None

    def changed(self):
        """Something was removed or replaced: rebuild the region from scratch next time."""
        self._region = None
        self.version += 1

    def append(self, a):
        """Add an annotation, updating the region in one step instead of rebuilding it."""
        self.annos.append(a)
        if self._region is not None:
            self._region = a.geom if self._region.is_empty else polygonal(self._region.union(a.geom))
        self.version += 1

    def region(self):
        """The layer's area: all its shapes merged (their holes stay holes where no other shape covers them)."""
        if self._region is None:
            self._region = polygonal(shapely.union_all([a.geom for a in self.annos]))
        return self._region

    def area(self):
        return self.region().area

    # ---- for undo: everything an edit can change, by reference (shapes are never copied)
    def _snapshot(self):
        return (self.name, self.color, tuple(self.annos), self._region)

    def _restore(self, snap):
        self.name, self.color, annos, self._region = snap
        self.annos = list(annos)
        self.version += 1


class Ruler:
    """One measurement: a straight line between two points, in slide pixels. Never edited in place (a change
    makes a new one), so a list of them can be kept for undo as it is."""
    __slots__ = ("x0", "y0", "x1", "y1")

    def __init__(self, x0, y0, x1, y1):
        self.x0, self.y0, self.x1, self.y1 = float(x0), float(y0), float(x1), float(y1)

    @property
    def length(self):
        """Length in slide pixels."""
        return math.hypot(self.x1 - self.x0, self.y1 - self.y0)


class RulerEdit:
    """An undoable change to a slide's measurements: the list as it was. Applying it swaps it with the current
    list, so the same object undoes and then redoes (kept in the document's history, like a cell edit)."""

    def __init__(self, doc, before):
        self.doc, self.before = doc, list(before)

    def apply(self):
        now = list(self.doc.rulers)
        self.doc.rulers = list(self.before)
        self.before = now
        self.doc._save_rulers()
        self.doc.changed(rebuild=False)
        return self


class JointStep:
    """One history step made of a shape edit (a state from AnnotationDoc.record) and a cell edit."""

    def __init__(self, doc, state, edit):
        self.doc, self.state, self.edit = doc, state, edit

    def apply(self):
        doc = self.doc
        back = doc._state(self.state[2])                 # the same layers as they are now, to go back
        doc._put(self.state)
        doc.changed(rebuild=False)
        return JointStep(doc, back, self.edit.apply())


class BothEdits:
    """One history step made of two edits that don't touch each other's data."""

    def __init__(self, first, second):
        self.first, self.second = first, second

    def apply(self):
        return BothEdits(self.first.apply(), self.second.apply())


class AnnotationDoc:
    """All annotation layers of one slide, in memory. Call `changed()` after editing; listeners are
    told. `store.save(doc)` writes what changed since the last save."""

    def __init__(self, store=None, slide_key=None, mpp=None, slide_name="", size=(0, 0), path=""):
        self.store = store                  # None: not saved (demo slides)
        self.slide_key = slide_key
        self.mpp = mpp                      # µm per pixel, for areas in mm²
        self.slide_name = slide_name
        self.size = size                    # slide width, height in pixels (recorded with the slide)
        self.origin = (0, 0)                # where the scanned area starts (MRXS, SCN): QuPath counts from there
        self.slide_path = str(path)
        self.layers = [Layer(n, c) for n, c in START_LAYERS]
        self.rulers = []                    # measurements (Ruler), kept with the slide but not part of any layer
        self.active = 0
        self.dirty = False
        self.listeners = []
        self._saved_layers = {}             # layer id -> (name, color, shown, position) as last saved
        self._saved_annos = {}              # annotation id -> (layer id, kind, geometry id)
        self._saved_active = None
        self._confirmed = ({}, {}, None)    # the same, as the writer thread last confirmed on disk
        self._undo = []                     # (label, state before) steps, newest last
        self._redo = []
        self._merge = None                  # (key, undo depth, time) of the last mergeable edit (edit_shapes)
        self._offset_run = None             # (key, {id: (geometry, kind) before the run}, total distance)

    # ---- undo / redo
    UNDO_LIMIT = 200

    def _state(self, layers):
        return (tuple(self.layers), self.active, {l: l._snapshot() for l in layers})

    def _put(self, state):
        layers, active, snaps = state
        self.layers = list(layers)
        for l, snap in snaps.items():
            l._restore(snap)
        self.active = max(0, min(active, len(self.layers) - 1))

    def record(self, label, layers=None):
        """Call just before an edit: remembers how the given layers (all by default) and the layer list
        look now, so undo() can put them back. Starting a new edit forgets what could be redone."""
        layers = self.layers if layers is None else [l for l in layers if l is not None]
        sessionlog.log("edit", f"{self.slide_name or '(no slide)'}: {label}")
        self._undo.append(history.step(label, self._state(layers)))
        del self._undo[:-self.UNDO_LIMIT]
        self._redo.clear()
        self._merge = None

    def push_step(self, label, edit):
        """Add an edit made elsewhere (cells: a cells.CellEdit, already applied) to this slide's history, so
        Ctrl+Z undoes it in order with the shape edits. `edit.apply()` must undo it and return what redoes it."""
        self._undo.append(history.step(label, edit))
        del self._undo[:-self.UNDO_LIMIT]
        self._redo.clear()
        self._merge = None

    def take_back(self, edit):
        """Undo the newest step if it is `edit`, leaving nothing to redo (it was never meant)."""
        if self._undo and self._undo[-1][1] is edit:
            self._undo.pop()[1].apply()

    def join_last(self, label, edit):
        """Make the newest history step (a shape edit from record(), or another edit) and `edit` (already
        applied) one step: Delete with shapes, cells and measurements selected undoes in one go."""
        if not self._undo:
            self.push_step(label, edit)
            return
        _lbl, state = self._undo.pop()
        joined = JointStep(self, state, edit) if isinstance(state, tuple) else BothEdits(state, edit)
        self._undo.append(history.step(label, joined))

    def _step(self, src, dst):
        if not src:
            return None
        label, state = src.pop()
        if hasattr(state, "apply"):                         # a cell edit (push_step)
            dst.append(history.step(label, state.apply(), new=False))
            return label
        dst.append(history.step(label, self._state(state[2]), new=False))        # the same layers as they are now, to go back
        self._put(state)
        self.changed(rebuild=False)
        return label

    def undo(self):
        """Undo the last edit. Returns its label, or None if there was nothing to undo."""
        return self._step(self._undo, self._redo)

    def redo(self):
        return self._step(self._redo, self._undo)

    def undo_label(self):
        return self._undo[-1][0] if self._undo else None

    def redo_label(self):
        return self._redo[-1][0] if self._redo else None

    # ---- measurements (the ruler tool)
    def set_rulers(self, rulers, label, join=False):
        """Replace the measurements as one undo step, and save them. `join`: share the newest step (a change
        to shapes or cells made at the same time) instead of adding one."""
        (self.join_last if join else self.push_step)(label, RulerEdit(self, self.rulers))
        self.rulers = list(rulers)
        self._save_rulers()
        self.changed(rebuild=False)

    def _save_rulers(self):
        """Write this slide's measurements (a handful of rows: all replaced) through the writer thread, in order
        with the saves; not a new dataset version, as no label or mask depends on them."""
        if self.store is None or self.slide_key is None:
            return
        key = self.slide_key
        ops = [("DELETE FROM rulers WHERE slide=?", (key,))]
        ops += [("INSERT INTO rulers (slide, position, x0, y0, x1, y1) VALUES (?,?,?,?,?,?)",
                 (key, i, r.x0, r.y0, r.x1, r.y1)) for i, r in enumerate(self.rulers)]
        self.store.submit(ops, versioned=False)

    def length_um(self, ruler):
        """A measurement's length in µm, or None when the slide has no pixel size."""
        return ruler.length * self.mpp if self.mpp else None

    # ---- edits
    def changed(self, layer=None, rebuild=True):
        """Tell listeners (and the autosave) about an edit. `rebuild`: the layer's region must be rebuilt."""
        if rebuild:
            for l in ([layer] if layer is not None else self.layers):
                l.changed()
        self.dirty = True
        for f in list(self.listeners):
            f()

    def add(self, geom, kind="polygon", layer=None, undoable=True):
        """Add a shape to a layer (the active one by default). Returns the Annotation, or None if empty."""
        geom = polygonal(geom)
        if geom.is_empty:
            return None
        made = None
        if not self.layers:                     # nothing to draw into: a new layer, in the same undo step
            if undoable:
                self.record(f"draw {kind}", [])
            made = self.new_layer()
            self.layers.append(made)
            self.active = 0
            layer = None
        lay = self.layers[self.active if layer is None else layer]
        if undoable and made is None:
            self.record(f"draw {kind}", [lay])
        a = Annotation(geom, kind)
        lay.append(a)
        self.changed(lay, rebuild=False)
        return a

    # ---- picking and changing shapes (the viewer's Select tool)
    def hit(self, x, y, tol=0.0, layer=None):
        """Shapes of shown layers (only layer index `layer`, if given) at slide point (x, y): inside it,
        or within `tol` slide px of its outline. [(layer index, Annotation)], smallest first, so a shape
        drawn inside another is picked first."""
        pt = shapely.Point(x, y)
        out = []
        for li, layer_ in enumerate(self.layers):
            if layer is not None and li != layer:
                continue
            if not layer_.shown or not layer_.annos:
                continue
            d = shapely.distance(np.array([a.geom for a in layer_.annos], dtype=object), pt)
            for a, dist in zip(layer_.annos, d):
                if dist <= tol:
                    out.append((a.geom.area, li, a))
        out.sort(key=lambda t: t[0])
        return [(li, a) for _area, li, a in out]

    def _clip(self, g):
        """A shape kept inside the slide."""
        w, h = self.size
        if w and h:
            g = g.intersection(shapely.box(0, 0, w, h))
        return polygonal(g)

    MERGE_S = 1.5                           # repeated grow / shrink presses this close: one undo step

    def edit_shapes(self, layer, annos, fn, label, merge=None):
        """Replace shapes of one layer by `fn(geometry)` (moved, resized), as one undoable edit. Returns
        the new Annotation objects (same database rows; kept inside the slide; a shape that would end up
        empty stays as it was). `merge`: a key; the same key again within MERGE_S seconds, with nothing
        else in between, joins the previous undo step (pressing Ctrl+= five times undoes in one go)."""
        lay = self.layers[layer]
        now = time.monotonic()
        if not self._joins(merge, now):
            self.record(label, [lay])
        new = []
        index = {id(a): i for i, a in enumerate(lay.annos)}
        for a in annos:
            i = index.get(id(a))
            if i is None:
                continue
            g = self._clip(fn(a.geom))
            if g.is_empty:
                new.append(a)
                continue
            b = Annotation(g, a.kind, a.id)                 # a new object: undo keeps the old one as it was
            lay.annos[i] = b
            new.append(b)
        self._merge = (merge, len(self._undo), now) if merge is not None else None
        self.changed(lay)
        return new

    def _joins(self, merge, now):
        """Whether an edit with this merge key joins the previous undo step (see edit_shapes)."""
        m = self._merge
        return (merge is not None and m is not None and m[0] == merge and m[1] == len(self._undo)
                and now - m[2] <= self.MERGE_S)

    def offset_shapes(self, layer, annos, d, label, tol=0.0):
        """Expand (d > 0, slide px) or contract (d < 0) shapes of one layer: every outline moved by the same
        distance (see `offset`). Presses in a row (within MERGE_S, nothing in between) are one undo step and
        are worked out from the shapes as they were before the first press, by the run's total distance, so
        expanding then contracting as often gives the shapes back exactly. Returns (new Annotations, total
        distance), or (None, total distance it would have been) when a shape would be contracted away (then
        nothing changes)."""
        lay = self.layers[layer]
        key = ("offset", layer, tuple(sorted(id(a) for a in annos)))
        run = self._offset_run
        if self._joins(key, time.monotonic()) and run is not None and run[0] == key:
            base, total = run[1], run[2] + d
        else:
            base, total = {id(a): (a.geom, a.kind) for a in annos}, d
        new_geoms = {}
        for a in annos:
            g0, kind = base.get(id(a), (a.geom, a.kind))
            g = self._clip(offset(g0, total, kind, tol)) if abs(total) > 1e-9 else g0
            if g.is_empty:
                return None, total
            new_geoms[id(a.geom)] = g
        new = self.edit_shapes(layer, annos, lambda g: new_geoms.get(id(g), g), label, merge=key)
        self._offset_run = (("offset", layer, tuple(sorted(id(a) for a in new))),
                            {id(b): base.get(id(a), (a.geom, a.kind)) for a, b in zip(annos, new)}, total)
        self._merge = (self._offset_run[0],) + self._merge[1:]
        return new, total

    def add_shapes(self, layer, shapes, label):
        """Add several shapes [(geometry, kind)] to a layer as one undoable edit (paste, duplicate).
        Returns the new Annotation objects; shapes are kept inside the slide."""
        lay = self.layers[layer]
        self.record(label, [lay])
        new = []
        for g, kind in shapes:
            g = self._clip(g)
            if not g.is_empty:
                a = Annotation(g, kind)
                lay.annos.append(a)
                new.append(a)
        self.changed(lay)
        return new

    def cut(self, layer, geom, label="cut"):
        """Cut `geom` out of every shape of a layer it overlaps (Alt with a drawing tool), as one undoable
        edit: a shape keeps its row with the rest of it, a shape cut away completely goes. Returns
        (shapes changed, shapes removed); (0, 0) and no edit if it overlaps nothing."""
        lay = self.layers[layer]
        geom = polygonal(geom)
        if geom.is_empty or not lay.annos:
            return 0, 0
        geoms = np.array([a.geom for a in lay.annos], dtype=object)
        hit = np.nonzero(shapely.intersects(geoms, geom) & ~shapely.touches(geoms, geom))[0]
        if not len(hit):
            return 0, 0
        rest = {}
        for i in hit.tolist():
            r = polygonal(lay.annos[i].geom.difference(geom))
            rest[i] = None if r.is_empty or r.area < 1e-9 * max(lay.annos[i].geom.area, 1.0) else r
        self.record(label, [lay])
        out, changed, removed = [], 0, 0
        for i, a in enumerate(lay.annos):
            if i not in rest:
                out.append(a)
            elif rest[i] is None:
                removed += 1
            else:
                out.append(Annotation(rest[i], a.kind, a.id))   # a new object: undo keeps the old one as it was
                changed += 1
        lay.annos = out
        self.changed(lay)
        return changed, removed

    def new_layer(self):
        """A new, empty layer with an unused color and name ("New layer", "New layer 2", ...); not added."""
        used = {l.color for l in self.layers}
        color = next((c for c in LAYER_COLORS if c not in used), LAYER_COLORS[len(self.layers) % len(LAYER_COLORS)])
        names = {l.name for l in self.layers}
        name, n = "New layer", 2
        while name in names:
            name, n = f"New layer {n}", n + 1
        return Layer(name, color)

    def mm2(self, px2):
        """Slide pixels² -> mm² (None when the pixel size is unknown)."""
        return px2 * self.mpp ** 2 / 1e6 if self.mpp else None

    def count(self):
        return sum(len(l.annos) for l in self.layers)

    def save(self):
        """Queue changes for the database (no-op for unsaved demo documents). True if something was queued."""
        return self.store.save(self) if self.store is not None else False

    # ---- masks
    def label_map(self, x, y, w, h, downsample=1.0, unlabelled=IGNORE):
        return label_map(self.layers, x, y, w, h, downsample, unlabelled)

    # ---- GeoJSON (export)
    def to_geojson(self, layers=None):
        """A GeoJSON FeatureCollection of the given layers (all by default): one feature per annotation,
        with QuPath's `objectType` and `classification` so QuPath can import it, and DIVA's layer and kind
        under `diva`. Holes are part of the shapes, so any tool reads them right. Positions count from the
        scanned area's corner (`origin`), as in QuPath, which crops the empty glass around it."""
        from . import shapestats
        chosen = self.layers if layers is None else layers
        ox, oy = self.origin
        feats = []
        for lay in chosen:
            li = self.layers.index(lay)
            rgb = [int(lay.color[k:k + 2], 16) for k in (1, 3, 5)]
            nums = shapestats.compute([a.geom for a in lay.annos])
            for j, a in enumerate(lay.annos):
                stats = {}                                    # the shape's numbers, in µm and µm² (px without a pixel size)
                for st in shapestats.STATS:
                    v = float(nums[st.key][j]) * shapestats.scale(st, self.mpp)
                    stats[st.key] = None if v != v else round(v, 4)
                feats.append({"type": "Feature", "geometry": mapping(moved(a.geom, -ox, -oy)),
                              "properties": {"objectType": "annotation",
                                             "classification": {**_class_json(lay.name), "color": rgb},
                                             "diva": {"layer": li, "kind": a.kind, "stats": stats,
                                                      "unit": "µm" if self.mpp else "px"}}})
        if layers is None:                                # all of it: the measurements too, as lines
            for r in self.rulers:
                feats.append({"type": "Feature", "geometry": {"type": "LineString",
                                                              "coordinates": [[r.x0 - ox, r.y0 - oy],
                                                                              [r.x1 - ox, r.y1 - oy]]},
                               # (QuPath refuses the whole file when a class has no color)
                               "properties": {"objectType": "annotation",
                                              "classification": {"name": "Measurement", "color": [255, 200, 0]},
                                              "diva": {"kind": "ruler"},
                                              "length_um": self.length_um(r)}})
        return {"type": "FeatureCollection",
                "diva": {"slide": self.slide_name, "size": list(self.size), "origin": [ox, oy],
                         "layers": [{"name": l.name, "color": l.color, "shown": l.shown} for l in self.layers]},
                "features": feats}

    def export_geojson(self, path, layers=None):
        Path(path).write_text(json.dumps(self.to_geojson(layers), separators=(",", ":")), encoding="utf-8")

    def from_geojson(self, data, origin=None):
        """Read a GeoJSON FeatureCollection (DIVA's export, or QuPath's: layers by class name). An older
        DIVA export's negative shapes are cut into their layer's other shapes, as they used to count.
        `origin`: what the file's positions count from (the default: what a DIVA export says)."""
        meta = data.get("diva") or data.get("demn") or {}
        ox, oy = origin if origin is not None else meta.get("origin") or (0, 0)
        if "layers" in meta:
            self.layers = [Layer(l["name"], l.get("color", "#e0524f"), l.get("shown", True)) for l in meta["layers"]]
        by_name = {l.name: i for i, l in enumerate(self.layers)}
        negatives = {}
        for f in data.get("features", []):
            props = f.get("properties") or {}
            d = props.get("diva") or props.get("demn") or {}
            li = d.get("layer")
            if li is None or not 0 <= li < len(self.layers):
                cls = class_of(props)[0] or "Annotation"
                if cls not in by_name:
                    self.layers.append(Layer(cls, "#5aa0e6"))
                    by_name[cls] = len(self.layers) - 1
                li = by_name[cls]
            if d.get("kind") == "ruler" and (f.get("geometry") or {}).get("type") == "LineString":
                c = f["geometry"]["coordinates"]
                if len(c) == 2:
                    self.rulers.append(Ruler(c[0][0] + ox, c[0][1] + oy, c[1][0] + ox, c[1][1] + oy))
                continue
            g = polygonal(shape(f["geometry"]))
            if not g.is_valid:
                g = polygonal(shapely.make_valid(g))
            if g.is_empty:
                continue
            g = moved(g, ox, oy)
            if d.get("positive", True) is False:          # an older export's negative shape
                negatives.setdefault(li, []).append(g)
            else:
                self.layers[li].annos.append(Annotation(g, d.get("kind", "polygon")))
        for li, negs in negatives.items():
            self.layers[li].annos = cut_negatives(self.layers[li].annos, negs)
        for l in self.layers:
            l.changed()


def moved(geom, dx, dy):
    return affinity.translate(geom, dx, dy) if dx or dy else geom


def _class_json(name):
    """A layer's name as QuPath writes a class: "Tumor: Positive" is its class Tumor with Positive under it."""
    parts = [p.strip() for p in name.split(": ")]
    return {"names": parts} if len(parts) > 1 and all(parts) else {"name": name}


def class_of(props):
    """(name, color) of a GeoJSON object's class, None for what it doesn't say. QuPath writes `name`, or `names`
    for a class under another ("Tumor: Positive"); before 0.4 `colorRGB`, one number, and `parentClass`."""
    c = (props or {}).get("classification")
    if isinstance(c, str):
        return c or None, None
    if not isinstance(c, dict):
        return None, None
    names, p = [], c
    while isinstance(p, dict) and p.get("name"):
        names.insert(0, str(p["name"]))
        p = p.get("parentClass")
    if isinstance(c.get("names"), list):
        names = [str(n) for n in c["names"] if n]
    rgb, color = c.get("color"), None
    if isinstance(c.get("colorRGB"), int):
        rgb = [(c["colorRGB"] >> k) & 255 for k in (16, 8, 0)]
    if isinstance(rgb, list) and len(rgb) in (3, 4):             # the fourth: how solid it is
        color = "#%02x%02x%02x" % tuple(max(0, min(255, int(v))) for v in rgb[:3])
    return ": ".join(names) or None, color


_CELL_TYPES = {"cell", "PathCellObject"}
_DETECTIONS = {"detection", "PathDetectionObject"}
CELL_MAX_UM = 100.0                          # a QuPath detection wider than this is an area, not a cell


def _flat(feats):
    """The objects, and those inside them (QuPath can nest them)."""
    for f in feats:
        if isinstance(f, dict):
            yield f
            inside = (f.get("properties") or {}).get("childObjects")
            if isinstance(inside, list):
                yield from _flat(inside)


def _cells_of(f, max_px):
    """An object's cells as [(x, y)]: the points of a point annotation, or a cell's or small detection's center
    (its nucleus's, if it has one). None: it isn't cells."""
    geo, kind = f.get("geometry") or {}, (f.get("properties") or {}).get("objectType")
    if geo.get("type") == "Point":
        return [geo["coordinates"][:2]]
    if geo.get("type") == "MultiPoint":
        return [c[:2] for c in geo["coordinates"]]
    if kind not in _CELL_TYPES and kind not in _DETECTIONS or geo.get("type") not in ("Polygon", "MultiPolygon"):
        return None
    g = shape(f.get("nucleusGeometry") or geo)
    x0, y0, x1, y1 = g.bounds
    if kind in _DETECTIONS and max(x1 - x0, y1 - y0) > max_px:
        return None
    c = g.centroid
    return [(c.x, c.y)] if not c.is_empty else []


def read_geojson(data, origin=(0, 0), mpp=None, cells=None):
    """The layers in a parsed GeoJSON file (DIVA's export or QuPath's) that hold areas, and how many of its objects
    were left out (lines; points and cells too, unless there is a list `cells` to add them to, as (x, y, class name or
    None, color or None, placed by a person)). `origin`: where the slide's scanned area starts, which QuPath counts
    from. Raises ValueError if it isn't GeoJSON."""
    if isinstance(data, list):
        data = {"features": data}
    elif isinstance(data, dict) and data.get("type") == "Feature":
        data = {"features": [data]}
    if not isinstance(data, dict) or not isinstance(data.get("features"), list):
        raise ValueError("not a GeoJSON file")
    ours = data.get("diva") or data.get("demn") or {}
    every = list(_flat(data["features"]))
    if ours or not any((f.get("properties") or {}).get("objectType") for f in every):
        origin = ours.get("origin") or (0, 0)                  # DIVA's file says; other tools count from the slide's corner
    areas, n_cells = [], 0
    doc = AnnotationDoc()
    doc.layers = []
    try:
        for f in every:
            spots = _cells_of(f, CELL_MAX_UM / (mpp or 0.5))
            if spots is None:
                if (f.get("geometry") or {}).get("type") in ("Polygon", "MultiPolygon", "GeometryCollection"):
                    areas.append(f)
            elif cells is not None:
                n_cells += 1
                name, color = class_of(f.get("properties"))
                by_hand = f["geometry"]["type"] in ("Point", "MultiPoint") \
                    and (f.get("properties") or {}).get("objectType") not in _DETECTIONS
                cells.extend((float(x) + origin[0], float(y) + origin[1], name, color, by_hand) for x, y in spots)
        doc.from_geojson({**data, "features": areas}, origin)
    except (KeyError, TypeError, IndexError, AttributeError, shapely.errors.ShapelyError) as e:
        raise ValueError(f"not a GeoJSON file of annotations: {e}") from None
    if "layers" not in ours:                                   # QuPath's classes come with their colors
        colors = dict(class_of(f.get("properties")) for f in areas)
        for lay in doc.layers:
            lay.color = colors.get(lay.name) or lay.color
    layers = [l for l in doc.layers if l.annos]
    return layers, len(every) - n_cells - sum(len(l.annos) for l in layers)


def same_shape_keys(geoms):
    """One key per shape, equal for the same outline however it is written (where it starts, which way round, tiny
    rounding): a shape that went through a file, or through QuPath, is still recognized."""
    g = shapely.transform(np.asarray(geoms, dtype=object), lambda c: np.round(c, 2) + 0.0)
    return shapely.to_wkb(shapely.normalize(g)).tolist()


# ---------------------------------------------------------------- database
_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value);
CREATE TABLE IF NOT EXISTS slides (
    key TEXT PRIMARY KEY, path TEXT, name TEXT, width INTEGER, height INTEGER, mpp REAL,
    active_layer INTEGER);
CREATE TABLE IF NOT EXISTS layers (
    id INTEGER PRIMARY KEY, slide TEXT NOT NULL, name TEXT, color TEXT, shown INTEGER, position INTEGER,
    created_version INTEGER, changed_version INTEGER, deleted_version INTEGER);
CREATE TABLE IF NOT EXISTS annotations (
    id INTEGER PRIMARY KEY, slide TEXT NOT NULL, layer_id INTEGER NOT NULL, positive INTEGER, kind TEXT,
    geom BLOB, minx REAL, miny REAL, maxx REAL, maxy REAL,
    created_version INTEGER, changed_version INTEGER, deleted_version INTEGER);
CREATE INDEX IF NOT EXISTS layers_slide ON layers (slide, deleted_version);
CREATE INDEX IF NOT EXISTS annos_slide ON annotations (slide, deleted_version);
CREATE INDEX IF NOT EXISTS annos_changed ON annotations (changed_version);
CREATE INDEX IF NOT EXISTS annos_deleted ON annotations (deleted_version);
CREATE TABLE IF NOT EXISTS cell_sets (
    id INTEGER PRIMARY KEY, slide TEXT NOT NULL, name TEXT, classes TEXT, width INTEGER, height INTEGER,
    area INTEGER, n INTEGER, created REAL, created_version INTEGER, changed_version INTEGER, deleted_version INTEGER);
CREATE TABLE IF NOT EXISTS cell_areas (
    set_id INTEGER NOT NULL, area INTEGER NOT NULL, n INTEGER, data BLOB, changed_version INTEGER,
    PRIMARY KEY (set_id, area));
CREATE INDEX IF NOT EXISTS cell_sets_slide ON cell_sets (slide, deleted_version);
CREATE TABLE IF NOT EXISTS rulers (
    slide TEXT NOT NULL, position INTEGER, x0 REAL, y0 REAL, x1 REAL, y1 REAL);
CREATE INDEX IF NOT EXISTS rulers_slide ON rulers (slide);
"""


class SaveError(Exception):
    """A background save failed; `recover()` has put the documents back to their last saved state."""


class AnnotationStore:
    """All slides' annotations in one SQLite database (Documents/DIVA/annotations.sqlite).

    WAL mode: DIVA is the one writer; readers (a trainer in another process) see a consistent
    snapshot and never block it. Keep read transactions short (a long one stops the log from being
    folded back into the database). The database must be on a local disk: WAL doesn't work over
    network drives.

    The interface thread never waits for the disk. `save(doc)` works out what changed (a few ms),
    gives new rows their ids, and queues the statements; a writer thread with its own connection runs
    them, one transaction and one new dataset version per save, in order. It also folds the log back
    into the database (a checkpoint) when the log has grown and nothing is waiting: on a slow laptop
    disk a checkpoint took 300-600 ms, which SQLite would otherwise do inside a save. (The log
    file's size can't tell when one is due: SQLite reuses the file, so the writer counts saves.)

    If a write fails (disk full, say), the writer drops the queued saves and remembers the error;
    `recover()` (called by the next autosave) returns every document to what was last confirmed on
    disk and marks it unsaved, so the next save sends everything again. Nothing is lost silently."""
    CHECKPOINT_EVERY = 100                # saves between checkpoints (about 3 MB of log)

    def __init__(self, path, readonly=False):
        self.path = Path(path)
        self.readonly = readonly
        if readonly:
            self.db = sqlite3.connect(f"file:{self.path.as_posix()}?mode=ro", uri=True, timeout=10,
                                      isolation_level=None, check_same_thread=False)
            self.db.execute("PRAGMA busy_timeout=10000")
            self._thread = None
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(self.path), timeout=10, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA busy_timeout=10000")
        self.db.executescript(_SCHEMA)
        self.db.execute("INSERT OR IGNORE INTO meta VALUES ('version', 0)")
        self.db.execute("INSERT OR IGNORE INTO meta VALUES ('schema', ?)", (SCHEMA_VERSION,))
        self._cut_negatives()
        self._drop_empty_defaults()
        self._reset_ids()
        self._q = queue.Queue()
        self._error = None
        self._docs = weakref.WeakSet()                 # documents with saves sent, for recover()
        self.written_version = self.version()          # last version the writer committed
        self._thread = threading.Thread(target=self._writer, name="annotation-writer", daemon=True)
        self._thread.start()

    def _cut_negatives(self):
        """Older databases: every live negative shape is cut out of its layer's other shapes (which keep
        their rows; one cut away completely is deleted) and then deleted, in one transaction under one new
        dataset version. Each layer covers exactly what it covered before. Runs before the writer starts."""
        db = self.db
        negs = db.execute("SELECT id, layer_id, geom FROM annotations WHERE positive=0 AND deleted_version IS NULL").fetchall()
        if not negs:
            db.execute("UPDATE meta SET value=? WHERE key='schema' AND value < ?", (SCHEMA_VERSION, SCHEMA_VERSION))
            return
        by_layer = {}
        for nid, lid, blob in negs:
            by_layer.setdefault(lid, []).append((nid, shapely.from_wkb(blob)))
        # a full copy first (the cut shapes' old outlines are overwritten): annotations.before-negatives.sqlite
        backup = self.path.with_name(self.path.stem + ".before-negatives" + self.path.suffix)
        if not backup.exists():
            dst = sqlite3.connect(str(backup))
            try:
                db.backup(dst)
            finally:
                dst.close()
        db.execute("BEGIN IMMEDIATE")
        try:
            v = int(db.execute("SELECT value FROM meta WHERE key='version'").fetchone()[0]) + 1
            db.execute("UPDATE meta SET value=? WHERE key='version'", (v,))
            for lid, items in by_layer.items():
                rows = db.execute("SELECT id, kind, geom FROM annotations WHERE layer_id=? AND deleted_version IS NULL "
                                  "AND (positive IS NULL OR positive<>0)", (lid,)).fetchall()
                shapes = [Annotation(shapely.from_wkb(b), k, id=i) for i, k, b in rows]
                kept = {a.id: a for a in cut_negatives(shapes, [g for _, g in items])}
                for a, (aid, _, _) in zip(shapes, rows):
                    b = kept.get(aid)
                    if b is None:
                        db.execute("UPDATE annotations SET deleted_version=? WHERE id=?", (v, aid))
                    elif b is not a:
                        x0, y0, x1, y1 = b.geom.bounds
                        db.execute("UPDATE annotations SET geom=?, minx=?, miny=?, maxx=?, maxy=?, changed_version=? "
                                   "WHERE id=?", (shapely.to_wkb(b.geom), x0, y0, x1, y1, v, aid))
                for nid, _ in items:
                    db.execute("UPDATE annotations SET deleted_version=? WHERE id=?", (v, nid))
            db.execute("UPDATE meta SET value=? WHERE key='schema'", (SCHEMA_VERSION,))
            db.execute("COMMIT")
        except BaseException:
            db.execute("ROLLBACK")
            raise

    def _drop_empty_defaults(self):
        """Older databases: slides started with Tumor, Stroma and Necrosis layers, saved with the slide's first edit.
        Those still empty and untouched (the same name and color, no live shapes) are marked deleted, under one new
        dataset version (rows are kept, as for every delete). Once only; runs before the writer starts."""
        db = self.db
        if db.execute("SELECT value FROM meta WHERE key='empty_defaults_removed'").fetchone():
            return
        db.execute("BEGIN IMMEDIATE")
        try:
            cond = " OR ".join("(name=? AND lower(color)=?)" for _ in OLD_DEFAULT_LAYERS)
            args = [x for n, c in OLD_DEFAULT_LAYERS for x in (n, c.lower())]
            ids = [r[0] for r in db.execute(
                f"SELECT id FROM layers l WHERE deleted_version IS NULL AND ({cond}) AND NOT EXISTS "
                "(SELECT 1 FROM annotations a WHERE a.layer_id = l.id AND a.deleted_version IS NULL)", args)]
            if ids:
                v = int(db.execute("SELECT value FROM meta WHERE key='version'").fetchone()[0]) + 1
                db.execute("UPDATE meta SET value=? WHERE key='version'", (v,))
                db.executemany("UPDATE layers SET deleted_version=? WHERE id=?", [(v, i) for i in ids])
            db.execute("INSERT OR REPLACE INTO meta VALUES ('empty_defaults_removed', ?)", (len(ids),))
            db.execute("COMMIT")
        except BaseException:
            db.execute("ROLLBACK")
            raise

    def _reset_ids(self):
        """Row ids are handed out here, so the interface knows them before the writer runs."""
        self._next_layer = (self.db.execute("SELECT max(id) FROM layers").fetchone()[0] or 0) + 1
        self._next_anno = (self.db.execute("SELECT max(id) FROM annotations").fetchone()[0] or 0) + 1

    # ---- writer thread
    def _writer(self):
        db = sqlite3.connect(str(self.path), timeout=10, isolation_level=None)
        db.execute("PRAGMA busy_timeout=10000")
        db.execute("PRAGMA synchronous=NORMAL")        # safe in WAL; a power cut loses at most the last save
        db.execute("PRAGMA wal_autocheckpoint=0")      # checkpoints happen below, between saves
        since = 0                                      # saves since the last checkpoint
        while True:
            job = self._q.get()
            try:
                if job is None:                         # close()
                    try:
                        db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                    except sqlite3.Error:
                        pass
                    db.close()
                    return
                if job == "checkpoint":
                    db.execute("PRAGMA wal_checkpoint(PASSIVE)")
                    since = 0
                    continue
                if self._error is not None:             # a save failed: drop the rest until recover()
                    continue
                ops, doc, confirmed = job[:3]
                versioned = job[3] if len(job) > 3 else True
                db.execute("BEGIN IMMEDIATE")
                try:
                    v = int(db.execute("SELECT value FROM meta WHERE key='version'").fetchone()[0])
                    if versioned:                       # library-only changes don't make a new dataset version
                        v += 1
                        db.execute("UPDATE meta SET value=? WHERE key='version'", (v,))
                    for sql, params in ops:
                        db.execute(sql, tuple(v if p is _V else p for p in params))
                    if self._error is None and self._fail_next:     # tests: simulate a failing disk
                        self._fail_next = False
                        raise sqlite3.OperationalError("disk I/O error (simulated)")
                    db.execute("COMMIT")
                except BaseException as e:
                    db.execute("ROLLBACK")
                    self._error = e
                    continue
                if doc is not None:
                    doc._confirmed = confirmed         # what is now really on disk
                self.written_version = v
                since += 1
                if since >= self.CHECKPOINT_EVERY and self._q.empty():
                    try:
                        db.execute("PRAGMA wal_checkpoint(PASSIVE)")   # never waits for readers
                        since = 0
                    except sqlite3.Error:
                        pass
            except BaseException as e:                 # never let the writer die silently
                self._error = e
            finally:
                self._q.task_done()

    _fail_next = False

    def submit(self, ops, versioned=True):
        """Queue other statements for the writer thread (the slide library): one transaction, in order with
        the saves. `versioned`: under a new dataset version (when annotations change), else not."""
        if self.readonly:
            raise RuntimeError("read-only store")
        if ops:
            self._q.put((list(ops), None, None, versioned))

    def flush(self):
        """Wait until every queued save is written (tests, and before closing)."""
        if self._thread is not None:
            self._q.join()

    def close(self):
        """Write what is queued, fold the log into the database, close."""
        if self._thread is not None and self._thread.is_alive():
            self._q.put(None)
            self._thread.join()
        self.db.close()

    def checkpoint(self):
        """Ask the writer to fold the log back into the database (it also does this by itself)."""
        if self._thread is not None:
            self._q.put("checkpoint")

    def version(self):
        """The dataset version on disk: raised by one with every save that changed something."""
        return int(self.db.execute("SELECT value FROM meta WHERE key='version'").fetchone()[0])

    @contextmanager
    def snapshot(self):
        """Read several things from one consistent moment (a short read transaction)."""
        self.db.execute("BEGIN")
        try:
            yield self
        finally:
            self.db.execute("COMMIT")

    # ---- slides
    @staticmethod
    def slide_key(slide_path):
        """A slide's key: its file name plus a short hash of its full path, so two slides with the same
        name in different folders never share annotations."""
        p = Path(slide_path).resolve()
        tag = hashlib.sha1(str(p).lower().encode("utf-8")).hexdigest()[:10]
        return f"{p.name}#{tag}"

    def load(self, slide_path, mpp=None, name="", size=(0, 0), key=None):
        """The slide's annotations as a document (default layers if it has none yet). `key`: the slide
        entry's annotation key (a copy in the slide library has its own); by default the file's."""
        key = key or self.slide_key(slide_path)
        doc = AnnotationDoc(self, key, mpp, name or Path(slide_path).name, size, slide_path)
        with self.snapshot():
            lrows = self.db.execute("SELECT id, name, color, shown FROM layers WHERE slide=? AND deleted_version "
                                    "IS NULL ORDER BY position, id", (key,)).fetchall()
            ever = self.db.execute("SELECT 1 FROM layers WHERE slide=? LIMIT 1", (key,)).fetchone()
            arows = self.db.execute("SELECT id, layer_id, kind, geom FROM annotations WHERE slide=? "
                                    "AND deleted_version IS NULL ORDER BY id", (key,)).fetchall()
            srow = self.db.execute("SELECT active_layer FROM slides WHERE key=?", (key,)).fetchone()
            rrows = self.db.execute("SELECT x0, y0, x1, y1 FROM rulers WHERE slide=? ORDER BY position",
                                    (key,)).fetchall()
        doc.rulers = [Ruler(*r) for r in rrows]
        if ever:                                         # saved before (even if every layer was deleted since)
            doc.layers = [Layer(n, c, bool(s), id=i) for i, n, c, s in lrows]
        by_id = {l.id: l for l in doc.layers}
        geoms = shapely.from_wkb([r[3] for r in arows]) if arows else []
        for (aid, lid, kind, _), g in zip(arows, geoms):
            if lid in by_id:
                by_id[lid].annos.append(Annotation(g, kind, id=aid))
        for l in doc.layers:
            l.changed()
        if srow and srow[0] is not None:
            doc.active = min(max(int(srow[0]), 0), max(0, len(doc.layers) - 1))
        doc._saved_layers, doc._saved_annos = self._state(doc)
        doc._saved_active = doc.active
        doc._confirmed = (doc._saved_layers, doc._saved_annos, doc.active)
        doc.dirty = False
        return doc

    @staticmethod
    def _state(doc):
        layers = {l.id: (l.name, l.color, bool(l.shown), i) for i, l in enumerate(doc.layers) if l.id is not None}
        annos = {a.id: (l.id, a.kind, id(a.geom)) for l in doc.layers for a in l.annos if a.id is not None}
        return layers, annos

    def save(self, doc):
        """Queue what changed since the last save, as one transaction under one new version. Returns at
        once (the writer thread does the disk work): True if something was queued, else False."""
        if self.readonly:
            raise RuntimeError("read-only store")
        if self._error is not None:
            raise SaveError(f"an earlier save failed ({self._error}); call recover()")
        if not doc.dirty:                       # untouched since loaded / saved (a new slide's default layers too)
            return False
        old_layers, old_annos = doc._saved_layers, doc._saved_annos
        new_layers = [l for l in doc.layers if l.id is None]
        new_annos = [(l, a) for l in doc.layers for a in l.annos if a.id is None]
        for l in new_layers:
            l.id, self._next_layer = self._next_layer, self._next_layer + 1
        for _, a in new_annos:
            a.id, self._next_anno = self._next_anno, self._next_anno + 1
        layers_now, annos_now = self._state(doc)
        gone_layers = [i for i in old_layers if i not in layers_now]
        gone_annos = [i for i in old_annos if i not in annos_now]
        edited_layers = [i for i, s in layers_now.items() if i in old_layers and old_layers[i] != s]
        edited_annos = [i for i, s in annos_now.items() if i in old_annos and old_annos[i] != s]
        # rows deleted in an earlier save and now back (undo): the same row is made live again
        back_layers = [i for i in layers_now if i not in old_layers]
        back_annos = [i for i in annos_now if i not in old_annos]
        doc.dirty = False
        if not (new_layers or new_annos or gone_layers or gone_annos or edited_layers or edited_annos
                or back_layers or back_annos or doc.active != doc._saved_active):
            return False
        key = doc.slide_key
        ops = [("INSERT INTO slides (key, path, name, width, height, mpp, active_layer) VALUES (?,?,?,?,?,?,?) "
                "ON CONFLICT(key) DO UPDATE SET path=excluded.path, name=excluded.name, width=excluded.width, "
                "height=excluded.height, mpp=excluded.mpp, active_layer=excluded.active_layer",
                (key, doc.slide_path, doc.slide_name, int(doc.size[0]), int(doc.size[1]), doc.mpp, doc.active))]
        for i, l in enumerate(doc.layers):
            if l in new_layers:
                ops.append(("INSERT INTO layers (id, slide, name, color, shown, position, created_version, changed_version)"
                            " VALUES (?,?,?,?,?,?,?,?)", (l.id, key, l.name, l.color, int(l.shown), i, _V, _V)))
        for lid in gone_layers:
            ops.append(("UPDATE layers SET deleted_version=? WHERE id=? AND deleted_version IS NULL", (_V, lid)))
            ops.append(("UPDATE annotations SET deleted_version=? WHERE layer_id=? AND deleted_version IS NULL", (_V, lid)))
        for lid in edited_layers + back_layers:
            name, color, shown, pos = layers_now[lid]
            ops.append(("UPDATE layers SET name=?, color=?, shown=?, position=?, changed_version=?, "
                        "deleted_version=NULL WHERE id=?", (name, color, int(shown), pos, _V, lid)))
        by_anno = {a.id: a for l in doc.layers for a in l.annos}
        if new_annos:
            wkb = shapely.to_wkb([a.geom for _, a in new_annos])
            for (l, a), blob in zip(new_annos, wkb):
                x0, y0, x1, y1 = a.geom.bounds
                ops.append(("INSERT INTO annotations (id, slide, layer_id, positive, kind, geom, minx, miny, maxx, maxy, "
                            "created_version, changed_version) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                            (a.id, key, l.id, 1, a.kind, blob, x0, y0, x1, y1, _V, _V)))
        # still-live shapes are written after any layer deletes above, and are marked live, so a shape
        # moved out of a layer that was then deleted (in the same save) survives
        for aid in edited_annos + back_annos:
            lid, kind, gid = annos_now[aid]
            if aid not in old_annos or old_annos[aid][2] != gid:   # back from deletion, or shape replaced
                a = by_anno[aid]
                x0, y0, x1, y1 = a.geom.bounds
                ops.append(("UPDATE annotations SET layer_id=?, positive=1, kind=?, geom=?, minx=?, miny=?, maxx=?, "
                            "maxy=?, changed_version=?, deleted_version=NULL WHERE id=?",
                            (lid, kind, shapely.to_wkb(a.geom), x0, y0, x1, y1, _V, aid)))
            else:
                ops.append(("UPDATE annotations SET layer_id=?, positive=1, kind=?, changed_version=?, "
                            "deleted_version=NULL WHERE id=?",
                            (lid, kind, _V, aid)))
        for aid in gone_annos:
            ops.append(("UPDATE annotations SET deleted_version=? WHERE id=? AND deleted_version IS NULL", (_V, aid)))
        doc._saved_layers, doc._saved_annos, doc._saved_active = layers_now, annos_now, doc.active
        self._docs.add(doc)
        self._q.put((ops, doc, (layers_now, annos_now, doc.active)))
        return True

    def failed(self):
        """The error that stopped saving, or None."""
        return self._error

    def recover(self):
        """After a failed save: put every document back to what is confirmed on disk, mark it unsaved
        (its unsaved rows lose their ids), and accept saves again. Returns the error, or None."""
        err = self._error
        if err is None:
            return None
        self.flush()
        self._reset_ids()
        for doc in list(self._docs):
            layers, annos, active = doc._confirmed
            # ids handed out for rows that never reached the disk are dropped (they are >= the next
            # free id); lower ids are rows on disk, live or deleted, and are updated in place
            steps = [st if isinstance(st, tuple) else st.state for _, st in doc._undo + doc._redo
                     if isinstance(st, (tuple, JointStep))]                         # not cell edits
            objs = list(doc.layers) + [l for st in steps for l in st[0]]
            for l in set(objs):
                if l.id is not None and l.id >= self._next_layer:
                    l.id = None
                for a in l.annos:
                    if a.id is not None and a.id >= self._next_anno:
                        a.id = None
            for st in steps:
                for snap in st[2].values():
                    for a in snap[2]:
                        if a.id is not None and a.id >= self._next_anno:
                            a.id = None
            doc._saved_layers, doc._saved_annos, doc._saved_active = layers, annos, active
            doc.dirty = True
        self._error = None
        return err

    # ---- for readers (the trainer)
    def counts(self):
        """{slide key: number of live annotations} for every slide in the database."""
        return dict(self.db.execute("SELECT slide, COUNT(*) FROM annotations WHERE deleted_version IS NULL "
                                    "GROUP BY slide").fetchall())

    def live(self, slide_key=None):
        """Current annotations: (id, slide, layer_id, kind, geometry) for one slide or all."""
        q = "SELECT id, slide, layer_id, kind, geom FROM annotations WHERE deleted_version IS NULL"
        rows = self.db.execute(q + (" AND slide=?" if slide_key else ""), (slide_key,) if slide_key else ()).fetchall()
        geoms = shapely.from_wkb([r[4] for r in rows]) if rows else []
        return [(r[0], r[1], r[2], r[3], g) for r, g in zip(rows, geoms)]

    def changes_since(self, version):
        """What changed after `version`: {"version": now, "changed": [rows as in live()], "deleted": [ids]}.
        `changed` holds added and edited annotations that still exist."""
        with self.snapshot():
            now = self.version()
            rows = self.db.execute("SELECT id, slide, layer_id, kind, geom FROM annotations WHERE "
                                   "changed_version > ? AND deleted_version IS NULL", (version,)).fetchall()
            deleted = [r[0] for r in self.db.execute("SELECT id FROM annotations WHERE deleted_version > ?", (version,))]
        geoms = shapely.from_wkb([r[4] for r in rows]) if rows else []
        return {"version": now, "deleted": deleted,
                "changed": [(r[0], r[1], r[2], r[3], g) for r, g in zip(rows, geoms)]}


_V = object()        # placeholder in queued statements for the version the writer assigns


# ---------------------------------------------------------------- where the database goes
def data_dir():
    """DIVA's own folder (Documents/DIVA), or $DIVA_DATA when set (tests). A folder left by the app's old name
    (Documents/DEMN) is renamed to it the first time, so nothing is lost."""
    env = os.environ.get("DIVA_DATA")
    if env:
        return Path(env)
    docs = Path.home() / "Documents"
    new, old = docs / APP_NAME, docs / "DEMN"
    if not new.exists() and old.is_dir():
        try:
            old.rename(new)
        except OSError:
            return old                  # in use or locked: keep using it rather than start empty
    return new


def database_path():
    return data_dir() / "annotations.sqlite"


# ---------------------------------------------------------------- masks
def downsample_for(slide_mpp, target_mpp):
    """The downsample that gives `target_mpp` µm per pixel on a slide scanned at `slide_mpp`
    (e.g. 1.0 µm/px on a 0.25 µm/px slide: 4). 1 when either is unknown."""
    if not slide_mpp or not target_mpp:
        return 1.0
    return float(target_mpp) / float(slide_mpp)


def rasterize(geom, x, y, w, h, downsample=1.0):
    """0/1 mask (uint8, rows × cols) of `geom` over the slide rectangle (x, y, w, h) in full-resolution
    pixels, sampled every `downsample` pixels. Holes stay 0; islands inside holes are 1 again."""
    from PIL import Image, ImageDraw
    cols, rows = max(1, int(round(w / downsample))), max(1, int(round(h / downsample)))
    img = Image.new("L", (cols, rows), 0)
    g = polygonal(geom)
    if not g.is_empty:
        g = polygonal(g.intersection(box(x - downsample, y - downsample, x + w + downsample, y + h + downsample)))
    if not g.is_empty:
        draw = ImageDraw.Draw(img)
        polys = list(g.geoms) if g.geom_type == "MultiPolygon" else [g]
        polys.sort(key=lambda p: -p.area)             # a container before the islands inside its holes

        def pts(ring):
            c = np.asarray(ring.coords)
            return [tuple(v) for v in ((c - (x, y)) / downsample - 0.5)]   # pixel centers

        for p in polys:
            draw.polygon(pts(p.exterior), fill=1)
            for hole in p.interiors:
                draw.polygon(pts(hole), fill=0)
    return np.asarray(img, dtype=np.uint8)


def label_map(layers, x, y, w, h, downsample=1.0, unlabelled=IGNORE):
    """Class map (uint8): 1 + the layer's index where a layer covers the pixel; `unlabelled` elsewhere.
    By default that is IGNORE (255): with partial annotations, unannotated tissue is unknown, so
    training should skip it. Pass unlabeled=0 when everything unannotated really is background.
    Where layers overlap, the later layer wins."""
    out = np.full((max(1, int(round(h / downsample))), max(1, int(round(w / downsample)))), unlabelled, np.uint8)
    for i, lay in enumerate(layers):
        m = rasterize(lay.region(), x, y, w, h, downsample)
        out[m > 0] = i + 1
    return out


def patch_table(layers, width, height, patch=256, downsample=1.0, min_coverage=0.5, grid=16):
    """Training patches on a regular grid over the slide: each `patch` × `patch` pixels at `downsample`.

    Coverage is measured on a quick low-resolution class map (`grid` × `grid` samples per patch)
    instead of exact geometry (about 60 ms for a 46,000-pixel slide, against 2.5 s exactly). Returns a dict of numpy
    arrays, one row per patch whose largest layer covers at least `min_coverage`:
      x, y       top-left corner in full-resolution slide pixels
      label      1 + index of the layer covering most of the patch
      coverage   share of the patch each layer covers (rows × layers)"""
    span = patch * downsample                          # patch size in full-resolution pixels
    ncols, nrows = int(np.ceil(width / span)), int(np.ceil(height / span))
    n_layers = len(layers)
    empty = {"x": np.zeros(0, np.int64), "y": np.zeros(0, np.int64), "label": np.zeros(0, np.uint8),
             "coverage": np.zeros((0, n_layers), np.float32)}
    if ncols == 0 or nrows == 0 or n_layers == 0:
        return empty
    lm = label_map(layers, 0, 0, ncols * span, nrows * span, span / grid)
    lm = lm[:nrows * grid, :ncols * grid].reshape(nrows, grid, ncols, grid)
    cov = np.stack([(lm == k + 1).mean(axis=(1, 3)) for k in range(n_layers)], axis=-1).reshape(-1, n_layers)
    best = cov.max(axis=1)
    keep = np.flatnonzero(best >= max(min_coverage, 1e-9))
    rows, cols = np.divmod(keep, ncols)
    return {"x": (cols * span).round().astype(np.int64), "y": (rows * span).round().astype(np.int64),
            "label": (cov[keep].argmax(axis=1) + 1).astype(np.uint8), "coverage": cov[keep].astype(np.float32)}
