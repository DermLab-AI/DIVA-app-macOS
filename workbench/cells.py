"""Cells: a slide's detected cells as one compact table, not objects.

A slide can have millions of cells, so each one is a row of 12 bytes in a NumPy table: center (x, y in
slide pixels), class, probability (0-255) and flags (edited by a person, deleted). Rows are sorted by
512 x 512 px area, with an index of where each area's rows start, so any part of the slide is a few
contiguous slices: clicking (`pick`), the lasso (`lasso`), counting in a box (`counts_in_rect`) and the
zoomed-out picture of counts (`count_image`) only look at the areas they need.

The GPU draws the cells as dots in one call (gpu.py); class colors and the threshold are numbers sent
per frame. Edits (`edit`: change class, delete) are undoable steps in the slide's annotation history and
mark their areas for saving. Deleted cells stay in the table, flagged, so a trainer can see what a person
rejected.

Cells added by hand (the cell point tool, `add_cell`) go at the end of the table, after the sorted rows,
so no existing row moves and every undo step keeps pointing at the right rows; finding cells looks at
that short tail as well. When the slide is opened again everything is sorted together.

Classes are [name, color, shown, removed]: a class can be renamed, recolored, hidden or removed (its
cells deleted) without touching other rows, so the class numbers stored with the cells never change.
Class edits are undoable too (ClassEdit). Up to 254 classes (the dot shader's color table).

Each detection or phenotype run adds classes of its own (the entry's fifth item is the run's id), so runs are
never matched against each other: hide, rename, recolor or delete one like any class. A hidden run class
isn't counted or trained on.

Saved in DIVA's database (annotations.sqlite): `cell_sets` (one row per set of cells: slide, name, classes)
and `cell_areas` (one row per 512 px area holding that area's cells packed together), under the same
dataset versions as the annotations. Only areas with edits are written again.
"""
import copy
import json
import re
import time

import numpy as np

from . import annotations as anno
from . import theme

AREA = 512                                  # cells are grouped by areas of this many slide pixels
DTYPE = np.dtype([("x", "<f4"), ("y", "<f4"), ("cls", "u1"), ("prob", "u1"), ("flags", "u1"), ("pad", "u1")])
EDITED, DELETED = 1, 2                      # flags: class changed by a person; deleted by a person
MOVED = 4                                   # with DELETED: where a hand-placed dot was before it was moved (not a
                                            # rejected nucleus, so a detector may still find one there)
MAX_CLASSES = 254                           # classes on a slide, the runs' own included
MAX_MODEL_CLASSES = 16                      # classes one phenotype model can tell apart
UNASSIGNED = 255                            # separate slot in the dot shader and saved cell rows
_OLD_UNASSIGNED = 16                        # ... its number in sets saved while there were 16 classes
UNASSIGNED_NAME = "Unassigned"
UNASSIGNED_COLOR = "#bac6d4"
NUCLEUS_MATCH_UM = 2.5                     # a hand-placed dot this close (µm) to another is the same nucleus: half
                                           # the detector's least spacing (5 px at 0.5 µm/px)
_LEGACY_NUCLEI = re.compile(r"Nucleus \(run [0-9]+\)")
CLASS_COLORS = [theme.NEGATIVE, theme.POSITIVE, "#b07ce8", "#e0524f", "#66bb6a", "#f0a030", "#e86fa8", "#5aa0e6",
                "#c9b458", "#4fc3c8", "#9aa0aa", "#ff8a65", "#7986cb", "#aed581", "#ba68c8", "#4db6ac"]
# demo classes: [name, color, shown, removed]
DEMO_CLASSES = [["Tumor cell", theme.NEGATIVE, True, False], ["CD8+ T cell", theme.POSITIVE, True, False],
                ["Stroma cell", "#b07ce8", True, False]]
PICTURE_UM = 16.0                           # the zoomed-out picture: one square per 16 µm
PICTURE_MAX = 4096                          # ... at most this many squares across


def _norm_class(c):
    """[name, color] or [name, color, shown, removed] (older saves) -> the full form, with the run id or None."""
    c = list(c)
    return [str(c[0]), str(c[1]), bool(c[2]) if len(c) > 2 else True, bool(c[3]) if len(c) > 3 else False,
            c[4] if len(c) > 4 else None]


def rgb(color):
    """'#rrggbb' -> (r, g, b) floats 0..1."""
    c = color.lstrip("#")
    return tuple(int(c[i:i + 2], 16) / 255 for i in (0, 2, 4))


class CellEdit:
    """One undoable cell edit: the rows and their (class, flags) before it. Applying it swaps them with
    the current values, so the same object undoes and then redoes (AnnotationDoc keeps it in its history)."""

    def __init__(self, cells, idx, cls, flags):
        self.cells, self.idx, self.cls, self.flags = cells, idx, cls, flags

    def apply(self):
        d = self.cells.data
        cur_cls, cur_flags = d["cls"][self.idx].copy(), d["flags"][self.idx].copy()
        d["cls"][self.idx], d["flags"][self.idx] = self.cls, self.flags
        self.cls, self.flags = cur_cls, cur_flags
        self.cells.changed(self.idx, cur_cls, cur_flags)
        return self


class CellAdd:
    """One undoable addition of cells at the end of the table (the cell point tool). Applying it takes them
    away again (they are always the last rows: the history is undone newest first), then puts them back."""

    def __init__(self, cells, recs):
        self.cells, self.recs, self.present = cells, recs, True

    def apply(self):
        if self.present:
            self.cells._truncate(len(self.cells) - len(self.recs))
        else:
            self.cells._append(self.recs)
        self.present = not self.present
        return self


class Steps:
    """Several undo steps as one (applied in turn; undone newest first)."""

    def __init__(self, steps):
        self.steps = list(steps)

    def apply(self):
        return Steps([s.apply() for s in reversed(self.steps)])


class ClassEdit:
    """One undoable change to the class list (rename, color, new, removed), with the cell edit that went
    with it (removing a class deletes its cells). Applying it puts the other list back: undo, then redo."""

    def __init__(self, cells, classes, cell_edit=None):
        self.cells, self.classes, self.cell_edit = cells, classes, cell_edit

    def apply(self):
        cs = self.cells
        cur = copy.deepcopy(cs.classes)
        cs.classes = copy.deepcopy(self.classes)
        ce = self.cell_edit.apply() if self.cell_edit is not None else None
        cs.classes_changed()
        return ClassEdit(cs, cur, ce)


class CellSet:
    """One slide's cells (one analysis run, or the demo generator), as a table sorted by 512 px area."""

    def __init__(self, slide_key, width, height, data, counts, name="Cells", classes=None, id=None, mpp=None):
        self.slide_key, self.width, self.height = slide_key, int(width), int(height)
        self.name = name
        self.classes = [_norm_class(c) for c in (DEMO_CLASSES if classes is None else classes)][:MAX_CLASSES]
        self.classes_dirty = False           # the class list changed since saved
        self.id = id                         # cell_sets row (None until first saved)
        self.mpp = mpp
        self.cols, self.rows = -(-self.width // AREA), -(-self.height // AREA)
        self.data = data                     # DTYPE rows, sorted by area; then cells added by hand
        self.start = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)   # area k: start[k]..start[k+1]
        self._added_index = None             # (row numbers in area order, offsets into those rows)
        self.n_sorted = len(data)            # rows from n_sorted on were added since loading (not sorted)
        self.dirty = set()                   # areas to write again
        self.listeners = []                  # f(cells, idx) after an edit (or undo / redo)
        self._inst = None                    # float32 (n, 4) for the GPU, made when first asked for
        self._pic = None                     # the zoomed-out picture and its counts (count_image)
        self.picture_version = 0

    @classmethod
    def from_points(cls, slide_key, width, height, x, y, klass, prob, **kw):
        """A set from cell centers (slide px), classes (0..3) and probabilities (0..1)."""
        cols, rows = -(-int(width) // AREA), -(-int(height) // AREA)
        x = np.clip(np.asarray(x, np.float32), 0, width - 1e-3)
        y = np.clip(np.asarray(y, np.float32), 0, height - 1e-3)
        area = (y // AREA).astype(np.int64) * cols + (x // AREA).astype(np.int64)
        order = np.argsort(area, kind="stable")
        d = np.zeros(len(x), DTYPE)
        d["x"], d["y"] = x[order], y[order]
        d["cls"] = np.asarray(klass)[order].astype(np.uint8)
        d["prob"] = np.round(np.clip(np.asarray(prob)[order], 0, 1) * 255).astype(np.uint8)
        counts = np.bincount(area, minlength=cols * rows)
        s = cls(slide_key, width, height, d, counts, **kw)
        s.dirty = set(np.flatnonzero(counts).tolist())
        return s

    def __len__(self):
        return len(self.data)

    # ---- finding cells
    def area_slices(self, x0, y0, x1, y1, start=None):
        """Row slices covering the slide rectangle (x0, y0)-(x1, y1): one per row of areas."""
        if start is None:
            start = self.start
        c0, c1 = max(0, int(x0 // AREA)), min(self.cols - 1, int(x1 // AREA))
        r0, r1 = max(0, int(y0 // AREA)), min(self.rows - 1, int(y1 // AREA))
        out = []
        if c1 < c0:
            return out
        for r in range(r0, r1 + 1):                       # one row of areas is one contiguous run
            a, b = int(start[r * self.cols + c0]), int(start[r * self.cols + c1 + 1])
            if b > a:
                out.append(slice(a, b))
        return out

    def _added_by_area(self):
        """Group appended rows once so hit-testing and saving can go straight to an area's rows."""
        if self._added_index is None:
            areas = self._area_of(slice(self.n_sorted, None))
            order = np.argsort(areas, kind="stable") + self.n_sorted
            counts = np.bincount(areas, minlength=self.cols * self.rows)
            self._added_index = order, np.concatenate(([0], counts.cumsum()))
        return self._added_index

    def _rows_in(self, x0, y0, x1, y1):
        """Rows of the areas covering a slide rectangle (some may lie outside it), and added rows near it."""
        sl = self.area_slices(x0, y0, x1, y1)
        out = [np.arange(s.start, s.stop) for s in sl]
        if len(self.data) > self.n_sorted:
            rows, start = self._added_by_area()
            added = self.area_slices(x0 - AREA, y0 - AREA, x1 + AREA, y1 + AREA, start)
            if added:
                idx = np.concatenate([rows[s] for s in added])
                t = self.data[idx]
                near = (t["x"] >= x0 - AREA) & (t["x"] <= x1 + AREA) & (t["y"] >= y0 - AREA) & (t["y"] <= y1 + AREA)
                out.append(np.sort(idx[near]))
        return np.concatenate(out) if out else np.zeros(0, np.int64)

    def _area_of(self, rows):
        d = self.data
        return ((d["y"][rows] // AREA).astype(np.int64) * self.cols + (d["x"][rows] // AREA).astype(np.int64))

    # ---- adding cells by hand (the cell point tool)
    def add_cell(self, x, y, k=UNASSIGNED, prob=1.0):
        """A new cell of class k at slide (x, y), at the end of the table. Returns the CellAdd step (already
        applied) for the undo history."""
        rec = np.zeros(1, DTYPE)
        rec["x"], rec["y"] = min(max(float(x), 0.0), self.width - 1e-3), min(max(float(y), 0.0), self.height - 1e-3)
        rec["cls"], rec["prob"] = int(k), int(round(min(max(prob, 0.0), 1.0) * 255))
        if k != UNASSIGNED:
            rec["flags"] = EDITED
        self._append(rec)
        return CellAdd(self, rec)

    def add_cells(self, x, y, k, prob, flags):
        """New cells at the end of the table (pasted, duplicated, merged), each with the class, probability and
        hand-set mark given. Returns the CellAdd step (already applied) for the undo history."""
        rec = np.zeros(len(x), DTYPE)
        rec["x"] = np.clip(np.asarray(x, np.float64), 0.0, self.width - 1e-3)
        rec["y"] = np.clip(np.asarray(y, np.float64), 0.0, self.height - 1e-3)
        rec["cls"], rec["prob"] = k, prob
        rec["flags"] = np.asarray(flags, np.uint8) & np.uint8(EDITED)
        self._append(rec)
        return CellAdd(self, rec)

    def nearest(self, x, y, radius, skip=None):
        """(row, distance) of the live cell nearest slide point (x, y) within `radius` px, hidden classes too (not
        hidden runs), or None.
        `skip`: a row to leave out."""
        idx = self._rows_in(x - radius, y - radius, x + radius, y + radius)
        idx = idx[((self.data["flags"][idx] & DELETED) == 0) & self.counted()[self.data["cls"][idx]]]
        if skip is not None:
            idx = idx[idx != skip]
        if not len(idx):
            return None
        dist = np.hypot(self.data["x"][idx].astype(np.float64) - x, self.data["y"][idx].astype(np.float64) - y)
        i = int(np.argmin(dist))
        return (int(idx[i]), float(dist[i])) if dist[i] <= radius else None

    def move_cells(self, rows, dx, dy):
        """Move cells by (dx, dy) slide px, kept on the slide. Rows are sorted by place, so a moved cell is a new row
        at the end and its old one is deleted. Returns (the undo step, already applied; the new rows)."""
        rows = np.unique(np.asarray(rows, np.int64))
        rec = self.data[rows].copy()
        dx = min(max(float(dx), -float(rec["x"].min())), self.width - 1e-2 - float(rec["x"].max()))
        dy = min(max(float(dy), -float(rec["y"].min())), self.height - 1e-2 - float(rec["y"].max()))
        rec["x"] += dx
        rec["y"] += dy
        gone = rec["flags"] | np.uint8(DELETED)
        gone[rec["prob"] == 255] |= np.uint8(MOVED)        # placed by hand: certain
        away = CellEdit(self, rows, rec["cls"].copy(), gone).apply()
        self._append(rec)
        return Steps([away, CellAdd(self, rec)]), np.arange(len(self.data) - len(rec), len(self.data))

    # ---- runs: each run's dots get classes of their own, so runs never mix
    def add_nuclei(self, x, y, score, name="Nuclei", run=None):
        """A detector run's points as a new class: earlier dots, deleted ones too, don't hold any back. Returns
        (how many, the undo step or None)."""
        recs = np.zeros(len(x), DTYPE)
        recs["x"] = np.clip(x, 0, self.width - 1e-3)
        recs["y"] = np.clip(y, 0, self.height - 1e-3)
        recs["prob"] = np.round(np.clip(score, 0, 1) * 255).astype(np.uint8)
        if not len(recs):
            return 0, None
        before = copy.deepcopy(self.classes)
        recs["cls"] = self._run_class(name, None, run)
        return len(recs), self._add_run(recs, before)

    def add_predictions(self, x, y, labels, classes, score, run=None):
        """A phenotype run's points, in classes of their own named after `classes` ([(name, color)], which
        `labels` index). An empty class of that name is used; one with cells isn't, so the run's is named
        "name (run n)". Predictions are never marked EDITED, so they are not training labels. Returns
        (how many, the undo step or None)."""
        if not len(x):
            return 0, None
        before = copy.deepcopy(self.classes)
        labels = np.asarray(labels, np.int64)
        remap = np.zeros(len(classes), np.int64)
        try:
            for j in np.unique(labels).tolist():
                name, color = classes[j]
                same = [k for k, c in enumerate(self.classes)
                        if not c[3] and c[0].strip().casefold() == name.strip().casefold()]
                empty = next((k for k in same if not len(self.rows_of_class(k))), None)
                if empty is not None:
                    self.classes[empty][4] = run
                    remap[j] = empty
                else:
                    remap[j] = self._run_class(f"{name} (run {run})" if same else name, color, run)
        except ValueError:
            self.classes = before
            raise
        recs = np.zeros(len(x), DTYPE)
        recs["x"] = np.clip(np.asarray(x, np.float64), 0, self.width - 1e-3)
        recs["y"] = np.clip(np.asarray(y, np.float64), 0, self.height - 1e-3)
        recs["cls"] = remap[labels]
        recs["prob"] = np.round(np.clip(np.asarray(score), 0, 1) * 255).astype(np.uint8)
        return len(recs), self._add_run(recs, before)

    def add_imported(self, spots):
        """Cells and points read from a file ([(x, y, class name or None, color or None, placed by a person)]) in the
        classes of the same names, new classes for the rest; ones already there aren't added twice. Points a person
        placed count as labels. Returns (how many, the undo step or None)."""
        before = copy.deepcopy(self.classes)
        by_name = {c[0].strip().casefold(): k for k, c in reversed(list(enumerate(self.classes))) if not c[3]}
        recs = np.zeros(len(spots), DTYPE)
        recs["x"] = np.clip([s[0] for s in spots], 0, self.width - 1e-3)
        recs["y"] = np.clip([s[1] for s in spots], 0, self.height - 1e-3)
        recs["prob"] = 255
        recs["flags"] = [EDITED if s[4] and s[2] else 0 for s in spots]
        new = {}
        for name, color in {(s[2] or "Cells", s[3]): None for s in spots}:
            if name.strip().casefold() not in by_name:
                new.setdefault(name.strip().casefold(), (name, color))
        if len(self.classes) + len(new) > MAX_CLASSES:
            raise ValueError(f"A slide can hold {MAX_CLASSES} cell classes, deleted ones included")
        for key, (name, color) in new.items():
            by_name[key] = self._run_class(name, color, None)
        recs["cls"] = [by_name[(s[2] or "Cells").strip().casefold()] for s in spots]

        def keys(d):
            return np.stack([d["cls"].astype(np.int64), np.round(d["x"] * 10).astype(np.int64),
                             np.round(d["y"] * 10).astype(np.int64)], 1)
        there = set(map(tuple, keys(self.data[(self.data["flags"] & DELETED) == 0]).tolist()))
        fresh = np.ones(len(recs), bool)
        for i, k in enumerate(map(tuple, keys(recs).tolist())):
            fresh[i] = k not in there
            there.add(k)
        recs = recs[fresh]
        if not len(recs):
            self.classes = before
            return 0, None
        self.classes_changed()
        self._append(recs)
        return len(recs), ClassEdit(self, before, CellAdd(self, recs))

    def _next_color(self):
        used = {c[1] for c in self.classes if not c[3]}
        return next((c for c in CLASS_COLORS if c not in used), CLASS_COLORS[len(self.classes) % len(CLASS_COLORS)])

    def _run_class(self, name, color, run):
        if len(self.classes) >= MAX_CLASSES:
            raise ValueError(f"A slide can hold {MAX_CLASSES} cell classes, deleted ones included")
        self.classes.append([name, color or self._next_color(), True, False, run])
        return len(self.classes) - 1

    def _add_run(self, recs, before):
        """Append a run's `recs`, its classes just added to the list `before`. Earlier runs' classes with dots
        where these are get hidden, so two runs aren't seen on top of each other. Returns the undo step, already
        applied."""
        x0, x1, y0, y1 = recs["x"].min(), recs["x"].max(), recs["y"].min(), recs["y"].max()
        d = self.data
        there = ((d["flags"] & DELETED) == 0) & (d["x"] >= x0) & (d["x"] <= x1) & (d["y"] >= y0) & (d["y"] <= y1)
        mine = set(recs["cls"].tolist())
        for k in np.unique(d["cls"][there]).tolist():
            if k < len(before) and k not in mine and before[k][4] is not None:
                self.classes[k][2] = False
        self.classes_changed()
        self._append(recs)
        return ClassEdit(self, before, CellAdd(self, recs))

    def class_of_run(self, run):
        """A class holding run `run`'s dots, or None."""
        return next((k for k, c in enumerate(self.classes)
                     if c[4] == run and not c[3] and len(self.rows_of_class(k))), None)

    def counted(self):
        """bool per class number (256 long): what counts and trains. Not removed classes, nor hidden runs (a
        hidden class of your own still counts)."""
        on = np.ones(256, bool)
        for k, c in enumerate(self.classes):
            on[k] = not c[3] and (c[4] is None or c[2])
        return on

    def _append(self, recs):
        n0 = len(self.data)
        self.data = np.concatenate([self.data, recs])
        self._added_index = None
        idx = np.arange(n0, len(self.data))
        if self._inst is not None:
            self._inst = np.concatenate([self._inst, np.empty((len(recs), 4), np.float32)])
            self._fill(idx)
        if self._pic is not None:                     # counted from "not there" (as if deleted) to there
            self._repaint(idx, self.data["cls"][idx], np.full(len(idx), DELETED, np.uint8))
        self.dirty.update(np.unique(self._area_of(idx)).tolist())
        for f in list(self.listeners):
            f(self, "rows")

    def _truncate(self, n):
        idx = np.arange(n, len(self.data))
        if not len(idx):
            return
        areas = np.unique(self._area_of(idx)).tolist()
        old_cls, old_flags = self.data["cls"][idx].copy(), self.data["flags"][idx].copy()
        self.data["flags"][idx] |= DELETED            # counted out of the picture, then dropped
        if self._pic is not None:
            self._repaint(idx, old_cls, old_flags)
        self.data = self.data[:n].copy()
        self._added_index = None
        if self._inst is not None:
            self._inst = self._inst[:n].copy()
        self.dirty.update(areas)
        for f in list(self.listeners):
            f(self, "rows")

    def shown(self, idx, threshold=0.0, by_class=True):
        """Which of the rows `idx` are drawn: not deleted, probability at or above the threshold, and (with
        `by_class`) of a class that is shown."""
        d = self.data
        ok = ((d["flags"][idx] & DELETED) == 0) & (d["prob"][idx] >= self._t(threshold))
        if by_class:
            ok &= self.class_on()[d["cls"][idx]]
        return ok

    def class_on(self):
        """bool per class number (256 long): shown and not removed."""
        on = np.zeros(256, bool)
        on[UNASSIGNED] = True
        for k, c in enumerate(self.classes):
            on[k] = c[2] and not c[3]
        return on

    def live_classes(self):
        """Numbers of the classes that aren't removed."""
        return [k for k, c in enumerate(self.classes) if not c[3]]

    def class_name(self, k):
        if k == UNASSIGNED:
            return UNASSIGNED_NAME
        return self.classes[k][0] if 0 <= k < len(self.classes) else f"Class {k}"

    @staticmethod
    def _t(threshold):
        return int(np.ceil(max(0.0, threshold) * 255 - 1e-6))

    def pick(self, x, y, radius, threshold=0.0):
        """The shown cell nearest slide point (x, y) within `radius` slide px, or None."""
        idx = self._rows_in(x - radius, y - radius, x + radius, y + radius)
        if not len(idx):
            return None
        idx = idx[self.shown(idx, threshold)]
        if not len(idx):
            return None
        d2 = (self.data["x"][idx] - x) ** 2 + (self.data["y"][idx] - y) ** 2
        i = int(np.argmin(d2))
        return int(idx[i]) if d2[i] <= radius * radius else None

    def lasso(self, poly, threshold=0.0):
        """Rows of the shown cells whose center is inside a shapely polygon."""
        x0, y0, x1, y1 = poly.bounds
        idx = self._rows_in(x0, y0, x1, y1)
        if not len(idx):
            return idx
        idx = idx[self.shown(idx, threshold)]
        anno.shapely.prepare(poly)
        return idx[anno.shapely.contains_xy(poly, self.data["x"][idx], self.data["y"][idx])]

    def brush_rows(self, ax, ay, bx, by, radius, threshold=0.0):
        """Visible cells whose centers lie under the swept brush circle."""
        idx = self._rows_in(min(ax, bx) - radius, min(ay, by) - radius,
                            max(ax, bx) + radius, max(ay, by) + radius)
        idx = idx[self.shown(idx, threshold)]
        x = self.data["x"][idx] - ax
        y = self.data["y"][idx] - ay
        dx, dy = bx - ax, by - ay
        length2 = dx * dx + dy * dy
        if length2:
            t = np.clip((x * dx + y * dy) / length2, 0, 1)
            x, y = x - t * dx, y - t * dy
        return idx[x * x + y * y <= radius * radius]

    def counts_in_rect(self, x0, y0, x1, y1, threshold=0.0):
        """Shown cells per user-defined class inside a slide rectangle."""
        idx = self._rows_in(x0, y0, x1, y1)
        if len(idx):
            d = self.data
            idx = idx[self.shown(idx, threshold)]
            inside = (d["x"][idx] >= x0) & (d["x"][idx] < x1) & (d["y"][idx] >= y0) & (d["y"][idx] < y1)
            idx = idx[inside]
        return np.bincount(self.data["cls"][idx], minlength=len(self.classes))[:len(self.classes)]

    def class_counts(self, threshold=0.0, by_class=True, include_unassigned=False):
        """Count cells at or above the threshold, optionally including the unassigned slot."""
        keep = self.shown(slice(None), threshold, by_class)
        size = UNASSIGNED + 1 if include_unassigned else len(self.classes)
        return np.bincount(self.data["cls"][keep], minlength=size)[:size]

    def rows_of_class(self, k, threshold=0.0):
        """Rows of the class's live cells (not deleted, at or above the threshold)."""
        return np.flatnonzero(self.shown(slice(None), threshold, by_class=False) & (self.data["cls"] == k))

    # ---- the class list (Label tab)
    def classes_changed(self):
        self.classes_dirty = True
        for f in list(self.listeners):
            f(self, None)

    def change_classes(self, fn, cell_edit=None):
        """Change the class list with fn(classes) (and a cell edit already made): returns the ClassEdit for
        the undo history."""
        before = copy.deepcopy(self.classes)
        fn(self.classes)
        self.classes_changed()
        return ClassEdit(self, before, cell_edit)

    def set_class_shown(self, k, shown):
        """Show or hide a class's cells (not an undo step, like hiding an annotation layer)."""
        if self.classes[k][2] != bool(shown):
            self.classes[k][2] = bool(shown)
            self.classes_changed()

    def add_class(self, name=None, color=None):
        """A new, empty class (returns (its number, ClassEdit)), or None when all MAX_CLASSES are used."""
        if len(self.classes) >= MAX_CLASSES:
            return None
        names = {c[0] for c in self.classes if not c[3]}
        if name is None:
            name, n = "New class", 2
            while name in names:
                name, n = f"New class {n}", n + 1
        if color is None:
            color = self._next_color()
        k = len(self.classes)
        return k, self.change_classes(lambda cl: cl.append([name, color, True, False, None]))

    def remove_class(self, k):
        """Remove a class and delete its cells (one ClassEdit)."""
        return self.remove_classes([k])

    def remove_classes(self, ks):
        """Remove classes and delete their cells (one ClassEdit)."""
        ce = self.edit(np.flatnonzero(self.shown(slice(None), 0.0, by_class=False)
                                      & np.isin(self.data["cls"], ks)), delete=True)

        def fn(cl):
            for k in ks:
                if k != UNASSIGNED:
                    cl[k][3] = True
        return self.change_classes(fn, ce)

    def merge_classes(self, ks, into):
        """Give the cells of the classes `ks` (UNASSIGNED too) the class `into` and remove those classes
        (one ClassEdit)."""
        ce = self.edit(np.flatnonzero(self.shown(slice(None), 0.0, by_class=False)
                                      & np.isin(self.data["cls"], ks)), cls=into)

        def fn(cl):
            for k in ks:
                if k != UNASSIGNED:
                    cl[k][3] = True
        return self.change_classes(fn, ce)

    # ---- pictures for the GPU
    def instances(self):
        """float32 (n, 4): x, y, class, probability (0..1; -1 for deleted cells, so never drawn)."""
        if self._inst is None:
            self._inst = np.empty((len(self.data), 4), np.float32)
            self._fill(slice(None))
        return self._inst

    def _fill(self, rows):
        d, a = self.data, self._inst
        a[rows, 0], a[rows, 1], a[rows, 2] = d["x"][rows], d["y"][rows], d["cls"][rows]
        a[rows, 3] = np.where(d["flags"][rows] & DELETED, -1.0, d["prob"][rows] / 255.0)

    def grid_px(self):
        """Slide px per square of the zoomed-out picture."""
        g = max(8.0, PICTURE_UM / (self.mpp or 0.5))
        return max(g, self.width / PICTURE_MAX, self.height / PICTURE_MAX)

    def _colors(self, K):
        colors = [rgb(UNASSIGNED_COLOR)] + [rgb(c[1]) for c in self.classes]
        return np.array((colors + [(0, 0, 0)] * K)[:K], np.float32)

    def _vis(self, K):
        """1 for each shown class, 0 for hidden, removed or no longer existing ones; K long."""
        shown = [1.0] + [float(c[2] and not c[3]) for c in self.classes]
        return np.array((shown + [0.0] * K)[:K], np.float32)

    @staticmethod
    def _picture_class(klass):
        # Keep the unassigned column first so a new class only adds a column at the end.
        return np.where(klass == UNASSIGNED, 0, klass.astype(np.int64) + 1)

    def _style(self):
        return tuple((c[1], c[2] and not c[3]) for c in self.classes)

    def count_levels(self, threshold=0.0):
        """The zoomed-out pictures: per square, the shown cells' class colors mixed by count, more opaque
        where there are more cells; [(picture (h, w, 4) uint8 premultiplied RGBA, slide px per square)],
        finest (grid_px(), 16 µm) first, each next one with squares twice as big. The counts are added up
        level by level, never averaged as colors (averaging would make sparse cells fade away when zoomed
        out), so the viewer shows the level whose squares are a few screen pixels. Kept: edits afterwards
        repaint only the squares they touch (see changed); `picture_version` counts changes."""
        P = self._pic
        K = 1 + len(self.classes)
        if P is not None and P["threshold"] == round(float(threshold), 4):
            self._sync_pic()
            return [(L["img"].reshape(L["gh"], L["gw"], 4), L["g"]) for L in P["levels"]]
        g = self.grid_px()
        gw, gh = max(1, int(np.ceil(self.width / g))), max(1, int(np.ceil(self.height / g)))
        d = self.data
        keep = self.shown(slice(None), threshold, by_class=False)      # every class; hidden ones aren't painted
        r = np.minimum(d["y"][keep] * (1 / g), gh - 1).astype(np.int64)
        c = np.minimum(d["x"][keep] * (1 / g), gw - 1).astype(np.int64)
        k = np.bincount((r * gw + c) * K + self._picture_class(d["cls"][keep]), minlength=gw * gh * K)
        k = k.reshape(gh, gw, K).astype(np.int32)
        levels = []
        while True:
            levels.append({"g": g, "gw": k.shape[1], "gh": k.shape[0], "k": k.reshape(-1, K),
                           "img": np.zeros((k.shape[0] * k.shape[1], 4), np.uint8)})
            if max(k.shape[:2]) <= 16:
                break
            ph, pw = k.shape[0] % 2, k.shape[1] % 2           # pad to even, then add up 2 x 2 squares
            if ph or pw:
                k = np.pad(k, ((0, ph), (0, pw), (0, 0)))
            k = k[0::2] + k[1::2]
            k = k[:, 0::2] + k[:, 1::2]
            g *= 2
        self._pic = P = {"threshold": round(float(threshold), 4), "K": K, "style": self._style(),
                         "colors": self._colors(K), "vis": self._vis(K), "levels": levels}
        for L in levels:
            n = L["k"].sum(1)
            nz = np.flatnonzero(n)                        # only squares with cells
            # fully opaque from the 95th percentile of cells per square up (a sample is enough)
            L["sat"] = max(2.0, float(np.percentile(n[nz[::max(1, len(nz) // 20000)]], 95))) if len(nz) else 2.0
            self._paint(L, nz)
        self.picture_version += 1
        return [(L["img"].reshape(L["gh"], L["gw"], 4), L["g"]) for L in levels]

    def count_image(self, threshold=0.0):
        """The finest zoomed-out picture (see count_levels)."""
        return self.count_levels(threshold)[0][0]

    def _sync_pic(self):
        """The kept pictures after class-list changes: more columns for new classes; repainted (same counts)
        when colors or visibility changed."""
        P = self._pic
        K = 1 + len(self.classes)
        grew = P["K"] < K
        if grew:                                          # new classes: no cells yet, just more columns
            for L in P["levels"]:
                L["k"] = np.pad(L["k"], ((0, 0), (0, K - P["K"])))
            P["K"] = K
        if grew or P["style"] != self._style():           # colors or visibility changed: repaint
            P["style"], P["colors"], P["vis"] = self._style(), self._colors(P["K"]), self._vis(P["K"])
            for L in P["levels"]:
                L["img"][:] = 0
                self._paint(L, np.flatnonzero(L["k"].any(1)))
            self.picture_version += 1

    def _paint(self, L, squares):
        P = self._pic
        k = L["k"][squares].astype(np.float32) * P["vis"]       # hidden classes don't show
        n = k.sum(1)
        mix = (k @ P["colors"]) / np.maximum(n, 1)[:, None]
        alpha = np.where(n > 0, 0.35 + 0.55 * np.clip(np.log1p(n) / np.log1p(L["sat"]), 0, 1), 0.0)
        L["img"][squares, :3] = np.round(mix * (alpha * 255)[:, None])
        L["img"][squares, 3] = np.round(alpha * 255)

    def _repaint(self, idx, old_cls, old_flags):
        """Rows `idx` changed from (old_cls, old_flags): update the kept pictures' counts and squares."""
        P = self._pic
        if P is None:
            return
        self._sync_pic()
        t = self._t(P["threshold"])
        d = self.data
        L0 = P["levels"][0]
        r = np.minimum(d["y"][idx] * (1 / L0["g"]), L0["gh"] - 1).astype(np.int64)
        c = np.minimum(d["x"][idx] * (1 / L0["g"]), L0["gw"] - 1).astype(np.int64)
        was = ((old_flags & DELETED) == 0) & (d["prob"][idx] >= t)
        now = self.shown(idx, P["threshold"], by_class=False)
        previous_class = self._picture_class(old_cls[was])
        current_class = self._picture_class(d["cls"][idx][now])
        for i, L in enumerate(P["levels"]):               # level i: base square (r, c) is in (r >> i, c >> i)
            sq = (r >> i) * L["gw"] + (c >> i)
            np.subtract.at(L["k"], (sq[was], previous_class), 1)
            np.add.at(L["k"], (sq[now], current_class), 1)
            self._paint(L, np.unique(sq))
        self.picture_version += 1

    # ---- edits
    def edit(self, idx, cls=None, delete=None, confirm_class=False):
        """Change class and / or delete (True) or bring back (False) the rows `idx`. Returns the CellEdit
        (already applied) for the undo history, or None if nothing changed."""
        idx = np.unique(np.asarray(idx, np.int64))
        if not len(idx):
            return None
        d = self.data
        old_cls, old_flags = d["cls"][idx].copy(), d["flags"][idx].copy()
        new_cls, new_flags = old_cls.copy(), old_flags.copy()
        if cls is not None:
            changed = new_cls != cls
            new_cls[:] = cls
            if cls == UNASSIGNED:
                new_flags &= ~np.uint8(EDITED)
            elif confirm_class:
                new_flags |= EDITED
            else:
                new_flags[changed] |= EDITED
        if delete is True:
            new_flags |= DELETED
        elif delete is False:
            new_flags &= ~np.uint8(DELETED)
        if np.array_equal(new_cls, old_cls) and np.array_equal(new_flags, old_flags):
            return None
        e = CellEdit(self, idx, new_cls, new_flags)
        e.apply()                                         # now holds the old values: applying again undoes
        return e

    def changed(self, idx, old_cls, old_flags):
        """Rows `idx` were edited (from old_cls, old_flags): refresh the GPU rows and the zoomed-out
        picture, mark their areas for saving, tell listeners."""
        if self._inst is not None:
            self._fill(idx)
        self._repaint(idx, old_cls, old_flags)
        self.dirty.update(np.unique(self._area_of(idx)).tolist())
        for f in list(self.listeners):
            f(self, idx)

    # ---- saving
    def area_blob(self, k):
        """Area k's cells, packed: its sorted rows, then any added there since loading."""
        part = self.data[int(self.start[k]):int(self.start[k + 1])].tobytes()
        if len(self.data) > self.n_sorted:
            rows, start = self._added_by_area()
            return part + self.data[rows[start[k]:start[k + 1]]].tobytes()
        return part


def _convert(cs, layers, counts):
    """A set saved with 16 as Unassigned: renumber those, and make each run that was kept apart as a layer
    (`layers`: [name, color, shown, removed, run id]; its number in the fourth byte of a row) a class. Every
    area is then written again with the next save."""
    d = cs.data
    d["cls"][d["cls"] == _OLD_UNASSIGNED] = UNASSIGNED
    for n, (name, color, shown, removed, run) in enumerate(layers, 1):
        loose = (d["pad"] == n) & (d["cls"] == UNASSIGNED) & ((d["flags"] & DELETED) == 0)
        if removed or not loose.any() or len(cs.classes) >= MAX_CLASSES:
            continue
        d["cls"][loose] = len(cs.classes)
        cs.classes.append([name, color, bool(shown), False, run])
    d["pad"] = 0
    cs.dirty.update(np.flatnonzero(counts).tolist())
    cs.classes_dirty = True


class CellStore:
    """Cell sets in DIVA's database (the AnnotationStore's file and writer thread)."""

    def __init__(self, store):
        self.store = store
        self._next = (store.db.execute("SELECT max(id) FROM cell_sets").fetchone()[0] or 0) + 1
        have = [r[1] for r in store.db.execute("PRAGMA table_info(cell_sets)")]
        for column, kind in (("layers", "TEXT"), ("unassigned", "INTEGER")):   # (a 0.20 trial kept runs apart)
            if column not in have:
                store.db.execute(f"ALTER TABLE cell_sets ADD COLUMN {column} {kind}")

    def slide_keys(self):
        with self.store.snapshot():
            return {row[0] for row in self.store.db.execute(
                "SELECT DISTINCT slide FROM cell_sets WHERE deleted_version IS NULL")}

    def latest(self, slide_key, mpp=None):
        """The slide's newest cell set, or None."""
        db = self.store.db
        with self.store.snapshot():
            row = db.execute("SELECT id, name, classes, width, height, layers, unassigned FROM cell_sets "
                             "WHERE slide=? AND deleted_version IS NULL ORDER BY id DESC LIMIT 1", (slide_key,)).fetchone()
            if row is None:
                return None
            sid, name, classes, w, h, layers, unassigned = row
            areas = db.execute("SELECT area, n, data FROM cell_areas WHERE set_id=? ORDER BY area", (sid,)).fetchall()
        cols, rows = -(-int(w) // AREA), -(-int(h) // AREA)
        counts = np.zeros(cols * rows, np.int64)
        parts = []
        for k, n, blob in areas:
            if 0 <= k < len(counts) and n:
                counts[k] = n
                parts.append(np.frombuffer(blob, DTYPE))
        data = np.concatenate(parts) if parts else np.zeros(0, DTYPE)
        cs = CellSet(slide_key, w, h, data.copy(), counts, name=name, classes=json.loads(classes or "null"),
                     id=sid, mpp=mpp)
        if unassigned != UNASSIGNED:
            _convert(cs, json.loads(layers or "null") or [], counts)
        legacy = {k for k, c in enumerate(cs.classes) if _LEGACY_NUCLEI.fullmatch(c[0])}
        if legacy:
            # Older runs used a generated class per import. Reclaim those slots and keep real labels.
            remap = np.arange(256, dtype=np.uint8)
            classes = []
            for k, klass in enumerate(cs.classes):
                if k in legacy:
                    remap[k] = UNASSIGNED
                else:
                    remap[k] = len(classes)
                    classes.append(klass)
            ids = cs.data["cls"]
            updated = remap[ids]
            cs.dirty.update(cs._area_of(np.flatnonzero(ids != updated)).tolist())
            ids[:] = updated
            cs.classes = classes
            cs.classes_dirty = True
        return cs

    def save(self, cells):
        """Queue the set's changed areas (all of them for a new set). True if something was queued."""
        new = cells.id is None
        if not new and not cells.dirty and not cells.classes_dirty:
            return False
        V = anno._V
        ops = []
        if new:
            cells.id, self._next = self._next, self._next + 1
            ops.append(("INSERT INTO cell_sets (id, slide, name, classes, width, height, area, n, created, "
                        "created_version, changed_version, unassigned) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                        (cells.id, cells.slide_key, cells.name, json.dumps(cells.classes), cells.width,
                         cells.height, AREA, len(cells), time.time(), V, V, UNASSIGNED)))
        else:
            ops.append(("UPDATE cell_sets SET classes=?, layers=NULL, unassigned=?, changed_version=? WHERE id=?",
                        (json.dumps(cells.classes), UNASSIGNED, V, cells.id)))
        for k in sorted(cells.dirty):
            blob = cells.area_blob(k)
            n = len(blob) // DTYPE.itemsize
            ops.append(("INSERT INTO cell_areas (set_id, area, n, data, changed_version) VALUES (?,?,?,?,?) "
                        "ON CONFLICT(set_id, area) DO UPDATE SET n=excluded.n, data=excluded.data, "
                        "changed_version=excluded.changed_version", (cells.id, k, n, blob, V)))
        cells.dirty = set()
        cells.classes_dirty = False
        self.store.submit(ops, versioned=True)
        return True

    def remove(self, cells):
        """Mark a set deleted (it stays on disk, like deleted annotations)."""
        if cells.id is not None:
            self.store.submit([("UPDATE cell_sets SET deleted_version=? WHERE id=? AND deleted_version IS NULL",
                                (anno._V, cells.id))], versioned=True)

    def copy(self, src_id, dst_key):
        """Copy a saved set (all its areas) to another slide key (a copy in the slide library)."""
        new, self._next = self._next, self._next + 1
        self.store.submit([
            ("INSERT INTO cell_sets (id, slide, name, classes, width, height, area, n, created, created_version, "
             "changed_version, layers, unassigned) SELECT ?, ?, name, classes, width, height, area, n, ?, ?, ?, layers, "
             "unassigned FROM cell_sets "
             "WHERE id=?",
             (new, dst_key, time.time(), anno._V, anno._V, src_id)),
            ("INSERT INTO cell_areas (set_id, area, n, data, changed_version) SELECT ?, area, n, data, ? "
             "FROM cell_areas WHERE set_id=?", (new, anno._V, src_id))], versioned=True)
        return new


def demo_cells(slide, n, slide_key, seed=None):
    """N made-up cells on a slide, placed where its thumbnail is darker (more cells on tissue), with random
    classes and probabilities. For trying the cell tools before cell detection exists."""
    rng = np.random.default_rng(seed)
    w, h = int(slide.width), int(slide.height)
    weight = None
    try:
        from PySide6.QtGui import QImage
        from .slides import qimage_array
        img = slide.thumb_pixmap(False).toImage().convertToFormat(QImage.Format_RGB32)
        tw, th = img.width(), img.height()
        if tw > 1 and th > 1:
            a = qimage_array(img)[..., :3].mean(-1)
            weight = np.clip(220 - a, 0, None).ravel() ** 1.5
            if weight.sum() <= 0:
                weight = None
    except Exception:
        weight = None
    if weight is not None:
        pix = rng.choice(weight.size, n, p=weight / weight.sum())
        py, px = np.divmod(pix, tw)
        x, y = (px + rng.random(n)) * (w / tw), (py + rng.random(n)) * (h / th)
    else:
        x, y = rng.random(n) * w, rng.random(n) * h
    klass = rng.choice(len(DEMO_CLASSES), n, p=[0.55, 0.2, 0.25])
    prob = rng.beta(5, 2, n)
    return CellSet.from_points(slide_key, w, h, x, y, klass, prob, name=f"Demo cells ({n:,})",
                               classes=DEMO_CLASSES, mpp=getattr(slide, "mpp", None))
