"""Quantify: measurements per slide and per region, over many slides, as one table (CSV export).

Asked for from the slide list (right-click slides or a folder, Analyze… > Quantify) or Analysis > Analyze…; the dialog
picks the regions and what to measure, and the work is a queued job (jobs.py), so the table comes when its turn has
come and gone. One row per slide and region:

- Regions: Whole tissue (the slide's stained tissue, features.tissue_mask) and annotation layers picked by name
  (capitals ignored: "Tumor" on every slide that has one). A slide without the layer has no row for it.
- Area of the region (mm²).
- Area classes: from an area model's or a clustering's runs (picked by name; each slide's newest run of it): each
  class's area in the region (mm²) and its share of the region.
- Nuclei: from a find-nuclei run (each slide's newest of that name): how many fall in the region, and per mm².
- Cell phenotypes: from a phenotype run (each slide's newest of that name): each predicted class's count in the
  region, and per mm².
  Point runs (nuclei, phenotypes) of a field of view count too, when a slide has no whole-slide run of that name:
  only the part of the region inside the field is measured, and the area it covers has its own column, so the
  density is per mm² of what was analyzed, never of the whole region.
- Cells: the slide's cells, by class: how many in the region, and per mm².

A slide without the run picked has those columns empty, never 0. The run used on each row is named (its analysis
ID) in the table and the CSV, whose head says the DIVA version, when and what was asked for, so a number can always
be traced back. Slides without a pixel size get no areas or densities (counts only).

- Spatial (spatial.py): bands around a layer's edge (margin and core, or bands every so many µm) are regions like
  the others, so everything above is measured in each; neighbors adds, for one cell class, the median distance to
  the nearest cell of each other class and the share with one within a set distance. Both need the slide's pixel
  size: a slide without one gets neither, and the line above the table says so.

Nothing is kept in the database: the CSV is the result, and the choices are remembered for the next time.
Reading the database happens here, at the job's turn (`gather`); measuring, which reads slide pixels for the
tissue, happens on the job's thread (`measure`)."""
import csv
import json
import threading
import time
from pathlib import Path

import numpy as np
import shapely
from PySide6.QtCore import QObject, QRectF, Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QGridLayout, QHBoxLayout, QHeaderView, QSpinBox,
                               QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from . import annotations as anno, branding, features, runs, sessionlog, spatial, theme, tissue_model, widgets
from .cells import DELETED, UNASSIGNED, UNASSIGNED_NAME
from .chrome import PanelDialog, _buttons

TISSUE = "Whole tissue"
MM2 = 1e6                              # µm² in a mm²


class Cancelled(Exception):
    pass


# ---------------------------------------------------------------- what there is to measure
def _cf(s):
    return tissue_model._cf(s)


POINT_KINDS = ("nuclei", "phenotype")


def _field(r):
    return (r.get("record") or {}).get("region")


def newest_run(run_store, key, kinds, title):
    """The slide's newest finished run of one of `kinds` called `title`, or None. Whole-slide runs first; a point
    run of a field of view only when there is no whole-slide one (its area is measured apart, see measure)."""
    rs = [r for r in run_store.for_slide(key) if r["kind"] in kinds and r["title"] == title
          and not (r.get("record") or {}).get("layer")]        # (a layer's run covers only its shapes: not counted)
    whole = [r for r in rs if _field(r) is None]
    fields = [r for r in rs if _field(r) is not None and r["kind"] in POINT_KINDS]
    rs = whole or fields
    return max(rs, key=lambda r: r["id"]) if rs else None


def choices(w, slides):
    """What the dialog offers for these slides: {"layers": [(name, n slides)], "area": [(title, n)],
    "nuclei": [(title, n)], "phenotype": [(title, n)], "cells": n slides with cells}."""
    keys = [w._cell_key(s) for s in slides]
    out = {"layers": [], "area": [], "nuclei": [], "phenotype": [], "cells": 0,
           "classes": {"cells": [], "phenotype": {}}}
    if w._store is not None:
        w.save_annotations()
        w._store.flush()
        out["layers"] = [(n, k) for n, _c, k, _ids in tissue_model.layer_names(w._store, keys)]
    if w.run_store is not None:
        for field, kinds in (("area", runs.AREA_KINDS), ("nuclei", ("nuclei",)), ("phenotype", ("phenotype",))):
            seen = {}
            for k in keys:
                for t in {r["title"] for r in w.run_store.for_slide(k)
                          if r["kind"] in kinds and (_field(r) is None or field != "area")}:
                    seen[t] = seen.get(t, 0) + 1
            out[field] = sorted(seen.items(), key=lambda x: (-x[1], x[0].casefold()))
        for title, _k in out["phenotype"]:
            names = {}
            for k in keys:
                r = newest_run(w.run_store, k, ("phenotype",), title)
                for c in ((r or {}).get("summary") or {}).get("classes", []):
                    names[c["name"]] = None
            out["classes"]["phenotype"][title] = list(names)
    names = {}
    for s in slides:
        cs = _cells_of(w, s)
        if cs is not None:
            out["cells"] += 1
            names.update(dict.fromkeys(c[0] for c in cs.classes))
    out["classes"]["cells"] = list(names)
    return out


def _cells_of(w, s):
    """The slide's cells: the open set (it may hold edits not yet saved), else the saved one, or None."""
    cs = w.cell_sets.get(id(s)) if hasattr(w, "cell_sets") else None
    if cs is None and w.cell_store is not None:
        try:
            cs = w.cell_store.latest(w._cell_key(s), getattr(s, "mpp", None))
        except Exception:
            cs = None
    return cs if cs is not None and len(cs.data) else None


# ---------------------------------------------------------------- reading (the job's turn, interface thread)
def gather(w, slides, opts):
    """Everything `measure` needs, read from the database now: one dict per slide."""
    keys = [w._cell_key(s) for s in slides]
    layer_ids = {}
    spatial_on = bool(opts.get("edge") or opts.get("neighbours"))
    if opts.get("layers") and w._store is not None:
        w.save_annotations()
        w._store.flush()
        want = {_cf(n) for n in opts["layers"]}
        for n, _c, _k, ids in tissue_model.layer_names(w._store, keys):
            if _cf(n) in want:
                layer_ids[_cf(n)] = ids
    out = []
    for s, key in zip(slides, keys):
        try:
            s.open()
        except Exception:
            pass
        d = {"slide": s, "name": s.name, "key": key, "mpp": getattr(s, "mpp", None), "regions": {}, "notes": []}
        if spatial_on:
            d["xy"] = spatial.pixel_size(s)
            d["size"] = (s.width, s.height) if getattr(s, "width", 0) else None
        for n in opts.get("layers") or []:
            ids = layer_ids.get(_cf(n))
            g = tissue_model.class_regions(w._store, key, [ids])[0] if ids else anno.EMPTY
            if not g.is_empty:
                d["regions"][n] = g
        if opts.get("area") and w.run_store is not None:
            r = newest_run(w.run_store, key, runs.AREA_KINDS, opts["area"])
            ov = w.run_overlay(r) if r is not None else None
            if ov is not None and ov.get("labels") is not None:
                d["area"] = {"run": r["id"], "labels": ov["labels"], "px": float(ov["px"]),
                             "classes": [c["name"] for c in (r.get("summary") or {}).get("classes", [])]}
        if opts.get("nuclei") and w.run_store is not None:
            r = newest_run(w.run_store, key, ("nuclei",), opts["nuclei"])
            o = w.run_store.objects(r["id"]) if r is not None else None
            if o is not None:
                d["nuclei"] = {"run": r["id"], "x": np.asarray(o["cx"], np.float64),
                               "y": np.asarray(o["cy"], np.float64), "field": _field(r)}
        if opts.get("phenotype") and w.run_store is not None:
            r = newest_run(w.run_store, key, ("phenotype",), opts["phenotype"])
            o = w.run_store.objects(r["id"]) if r is not None else None
            if o is not None:
                d["phenotype"] = {"run": r["id"], "x": np.asarray(o["cx"], np.float64),
                                  "y": np.asarray(o["cy"], np.float64), "cls": np.asarray(o["cls"], np.int64),
                                  "classes": [c["name"] for c in (r.get("summary") or {}).get("classes", [])],
                                  "field": _field(r)}
        if opts.get("cells"):
            cs = _cells_of(w, s)
            if cs is not None:
                live = ((cs.data["flags"] & DELETED) == 0) & cs.counted()[cs.data["cls"]]     # (not hidden runs)
                dd = cs.data[live]
                ids = dd["cls"].astype(np.int64)
                names = [c[0] for c in cs.classes]
                unassigned = ids == UNASSIGNED
                if unassigned.any():
                    ids[unassigned] = len(names)
                    names.append(UNASSIGNED_NAME)
                d["cells"] = {"set": cs.id, "x": dd["x"].astype(np.float64), "y": dd["y"].astype(np.float64),
                              "cls": ids, "classes": names}
        out.append(d)
    return out


# ---------------------------------------------------------------- measuring (the job's thread)
def _tissue_grid(tissue, s_mpp, px, shape):
    """The tissue mask (at features.MASK_MPP) on a map's grid (`px` level-0 px per cell)."""
    h, w = shape
    ry = np.minimum(((np.arange(h) + 0.5) * px * s_mpp / features.MASK_MPP).astype(int), tissue.shape[0] - 1)
    rx = np.minimum(((np.arange(w) + 0.5) * px * s_mpp / features.MASK_MPP).astype(int), tissue.shape[1] - 1)
    return tissue[np.ix_(ry, rx)]


def _shape_grid(g, px, shape):
    """Which cells of a map's grid have their center inside the shape (so a shape's edge counts each cell once)."""
    h, w = shape
    out = np.zeros(shape, bool)
    x0, y0, x1, y1 = g.bounds
    c0, c1 = max(0, int(x0 // px)), min(w, int(x1 // px) + 1)
    r0, r1 = max(0, int(y0 // px)), min(h, int(y1 // px) + 1)
    if c0 >= c1 or r0 >= r1:
        return out
    cx = (np.arange(c0, c1) + 0.5) * px
    cy = (np.arange(r0, r1) + 0.5) * px
    shapely.prepare(g)
    gx, gy = np.meshgrid(cx, cy)
    out[r0:r1, c0:c1] = shapely.contains_xy(g, gx, gy)
    return out


def _points_in(region, x, y, tissue, s_mpp):
    """Which points (level-0 px) fall in the region (a geometry, or TISSUE with its mask)."""
    if len(x) == 0:
        return np.zeros(0, bool)
    if isinstance(region, spatial.Band):
        return region.contains(x, y)
    if region is TISSUE:
        r = (y * s_mpp / features.MASK_MPP).astype(np.int64)
        c = (x * s_mpp / features.MASK_MPP).astype(np.int64)
        ok = (r >= 0) & (c >= 0) & (r < tissue.shape[0]) & (c < tissue.shape[1])
        out = np.zeros(len(x), bool)
        out[ok] = tissue[r[ok], c[ok]]
        return out
    x0, y0, x1, y1 = region.bounds
    near = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
    out = np.zeros(len(x), bool)
    if near.any():
        shapely.prepare(region)
        out[near] = shapely.contains_xy(region, x[near], y[near])
    return out


def _within(region, field, tissue, mpp, area):
    """The region cut to a run's field of view (level-0 x, y, w, h; None: the whole slide): (that part's area in
    mm² or None, the field's box as a geometry or None)."""
    if field is None:
        return area, None
    x, y, w, h = (float(v) for v in field)
    box = shapely.box(x, y, x + w, y + h)
    if not mpp:
        return None, box
    if isinstance(region, spatial.Band):
        return region.area_mm2((x, y, w, h)), box
    if region is TISSUE:
        f = mpp / features.MASK_MPP                         # level-0 px to mask cells
        r0, r1 = max(0, int(np.floor(y * f))), min(tissue.shape[0], int(np.ceil((y + h) * f)))
        c0, c1 = max(0, int(np.floor(x * f))), min(tissue.shape[1], int(np.ceil((x + w) * f)))
        if r0 >= r1 or c0 >= c1:
            return 0.0, box
        rr = (np.arange(r0, r1) + 0.5) / f                  # a mask cell counts when its center is in the field
        cc = (np.arange(c0, c1) + 0.5) / f
        inside = np.outer((rr >= y) & (rr < y + h), (cc >= x) & (cc < x + w))
        return float((tissue[r0:r1, c0:c1] & inside).sum()) * features.MASK_MPP ** 2 / MM2, box
    return float(shapely.intersection(region, box).area) * mpp ** 2 / MM2, box


def _regions(d, opts, tissue_of):
    """The slide's regions, [(name, region, extra row fields)], and its tissue mask if one was needed. A region is
    TISSUE, a layer's geometry, or a spatial.Band; the bands of a layer follow the layer."""
    out, tissue = [], None
    if opts.get("tissue"):
        tissue = tissue_of(d["slide"])
        out.append((TISSUE, TISSUE, {}))
    edge = opts.get("edge")
    for n, g in d["regions"].items():
        out.append((n, g, {}))
        if not edge or _cf(n) != _cf(edge["layer"]):
            continue
        xy = d.get("xy") or spatial.pixel_size(d["slide"], d["mpp"])
        if not d["mpp"] or xy is None:
            continue
        if tissue is None:
            tissue = tissue_of(d["slide"])
        asked = spatial.bands(edge)
        bands_mode = edge.get("mode") == "bands"
        reach = float(edge["reach"] if bands_mode else edge["margin"])
        fine = bands_mode and float(edge["step"]) < 40
        em = spatial.EdgeMap(g, tissue, d["mpp"], xy, d.get("size"), reach if not bands_mode else reach + 1,
                             cell_um=2.0 if fine else spatial.CELL_UM)
        if not em.has_front:
            d.setdefault("notes", []).append(f"no tissue outside {n}")
            continue
        for label, lo, hi in asked:
            out.append((f"{n}, {label}", em.band(lo, hi), {"from": lo, "to": hi}))
    return out, tissue


def _neighbours(d, opts):
    """(x, y of the cells of the class asked about, {other class: each one's distance to the nearest, µm}), or
    None."""
    nb = opts.get("neighbours")
    ce = d.get(nb["source"]) if nb else None
    xy = d.get("xy") or spatial.pixel_size(d["slide"], d["mpp"])
    if ce is None or not d["mpp"] or xy is None:
        return None
    mine, dist = spatial.neighbours(ce["x"], ce["y"], ce["classes"], ce["cls"], nb["cls"], xy)
    dist.pop(UNASSIGNED_NAME, None)
    return ce["x"][mine], ce["y"][mine], dist


def measure(d, opts, cancel=None, tissue_of=None):
    """The rows of one slide: [{"slide", "region", "area" (mm² or None), "classes": {name: (mm², share)},
    "nuclei": (n, per mm²) or None, "phenotypes": {name: (n, per mm²)}, "cells": {name: (n, per mm²)},
    "neighbours": {name: (median µm, % within)}, "runs": {...}}]."""
    mpp = d["mpp"]
    s_mpp = mpp or 0.5                                      # (only to place the tissue mask; no areas without mpp)
    if (opts.get("edge") or opts.get("neighbours")) and not mpp:
        d.setdefault("notes", []).append("no pixel size, so no spatial measures")
    regions, tissue = _regions(d, opts, tissue_of or features.tissue_mask)
    near = _neighbours(d, opts)
    rows = []
    for name, region, extra in regions:
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        band = isinstance(region, spatial.Band)
        if band:
            area = region.area_mm2()
        elif region is TISSUE:
            area = float(tissue.sum()) * features.MASK_MPP ** 2 / MM2 if mpp else None
        else:
            area = float(region.area) * mpp ** 2 / MM2 if mpp else None
        row = {"slide": d["name"], "key": d["key"], "region": name, "area": area, "mpp": mpp, "classes": {},
               "nuclei": None, "phenotypes": {}, "cells": {}, "neighbours": {}, "runs": {}, "covered": {}, **extra}
        if band:                                            # to show on the slide (a double-click on the row)
            row["outline"] = region.outline()
        elif region is not TISSUE:
            row["outline"] = [region]
        if near is not None:
            nx, ny, dist = near
            here = _points_in(region, nx, ny, tissue, s_mpp)
            for cname, v in dist.items():
                v = v[here]
                found = v[np.isfinite(v)]
                row["neighbours"][cname] = (float(np.median(found)) if len(found) else None,
                                            100 * float((v <= opts["neighbours"]["within"]).mean())
                                            if len(v) else None)
        a = d.get("area")
        if a is not None:
            L, px = a["labels"], a["px"]
            m = (region.grid(px, L.shape) if band else _tissue_grid(tissue, s_mpp, px, L.shape) if region is TISSUE
                 else _shape_grid(region, px, L.shape))
            one = (px * mpp) ** 2 / MM2 if mpp else None
            counts = np.bincount(L[m].ravel(), minlength=256)
            for k, cname in enumerate(a["classes"]):
                mm2 = float(counts[k]) * one if one else None
                share = (mm2 / area) if (mm2 is not None and area) else None
                if cname in row["classes"]:                 # two classes of one name: added together
                    p = row["classes"][cname]
                    mm2 = (p[0] or 0) + (mm2 or 0) if mpp else None
                    share = (mm2 / area) if (mm2 is not None and area) else None
                row["classes"][cname] = (mm2, share)
            row["runs"]["area"] = a["run"]
        nu = d.get("nuclei")
        if nu is not None:
            part, box = _within(region, nu.get("field"), tissue, mpp, area)
            inside = _points_in(region, nu["x"], nu["y"], tissue, s_mpp)
            if box is not None:
                inside &= shapely.contains_xy(box, nu["x"], nu["y"])
                row["covered"]["nuclei"] = part
            n = int(inside.sum())
            row["nuclei"] = (n, n / part if part else None)
            row["runs"]["nuclei"] = nu["run"]
        for key, field in (("phenotype", "phenotypes"), ("cells", "cells")):
            ce = d.get(key)
            if ce is None:
                continue
            part, box = _within(region, ce.get("field"), tissue, mpp, area)
            inside = _points_in(region, ce["x"], ce["y"], tissue, s_mpp)
            if box is not None:
                inside &= shapely.contains_xy(box, ce["x"], ce["y"])
                row["covered"][key] = part
            counts = np.bincount(ce["cls"][inside], minlength=len(ce["classes"]))
            for k, cname in enumerate(ce["classes"]):
                n = int(counts[k]) + (row[field].get(cname, (0, None))[0])
                row[field][cname] = (n, n / part if part else None)
            row["runs"][key] = ce["run"] if key == "phenotype" else ce["set"]
        rows.append(row)
    return rows


class QuantifyJob(QObject):
    """The measuring, on a worker thread (the job queue starts it). Signals arrive queued."""
    progress = Signal(str, float)
    finished = Signal(object)          # {"rows", "opts", "slides", "secs", "ended"}
    failed = Signal(str)

    def __init__(self, data, opts, tissue_of=None):
        super().__init__()
        self.data, self.opts, self.tissue_of = data, dict(opts), tissue_of
        self._cancel = threading.Event()
        self.thread = None

    def start(self):
        self.thread = threading.Thread(target=self._run, name="quantify", daemon=True)
        self.thread.start()

    def cancel(self):
        self._cancel.set()

    def _run(self):
        t0 = time.perf_counter()
        rows = []
        try:
            n = len(self.data)
            for i, d in enumerate(self.data):
                if self._cancel.is_set():
                    raise Cancelled()
                self.progress.emit(d["name"], i / max(1, n))
                rows += measure(d, self.opts, self._cancel, self.tissue_of)
            notes = {}
            for d in self.data:
                for note in dict.fromkeys(d.get("notes") or []):
                    notes[note] = notes.get(note, 0) + 1
            self.finished.emit({"rows": rows, "opts": self.opts, "notes": notes,
                                "slides": [d["name"] for d in self.data],
                                "secs": time.perf_counter() - t0, "ended": time.time()})
        except Cancelled:
            self.failed.emit("Canceled")
        except Exception as e:
            sessionlog.failure("Quantify", e)
            self.failed.emit(str(e))


# ---------------------------------------------------------------- the table
def columns(result):
    """[(header, f(row) -> text)] for the result's rows."""
    rows, opts = result["rows"], result["opts"]

    def num(v, fmt):
        return "" if v is None else format(v, fmt)
    cls = []
    for r in rows:
        cls += [c for c in r["classes"] if c not in cls]
    cel, phe = [], []
    for r in rows:
        cel += [c for c in r["cells"] if c not in cel]
        phe += [c for c in r.get("phenotypes", {}) if c not in phe]
    out = [("SLIDE", lambda r: r["slide"]), ("REGION", lambda r: r["region"]),
           ("AREA mm²", lambda r: num(r["area"], ".4f"))]
    edge, nb = opts.get("edge"), opts.get("neighbours")
    if edge:                                               # inside is negative; empty: no limit, or not a band
        out.append(("FROM µm", lambda r: num(r.get("from"), "g")))
        out.append(("TO µm", lambda r: num(r.get("to"), "g")))
    if edge or nb:
        out.append(("µm/px", lambda r: num(r.get("mpp"), ".4g")))
    if opts.get("area"):
        for c in cls:
            out.append((f"{c} mm²", lambda r, c=c: num(r["classes"].get(c, (None, None))[0], ".4f")))
            out.append((f"{c} %", lambda r, c=c: num(_pct(r["classes"].get(c, (None, None))[1]), ".2f")))
    def covered(key, head):
        if any(key in r.get("covered", {}) for r in rows):
            out.append((head, lambda r: num(r.get("covered", {}).get(key), ".4f") if key in r["runs"] and
                        key in r.get("covered", {}) else num(r["area"], ".4f") if key in r["runs"] else ""))
    if opts.get("nuclei"):
        covered("nuclei", "NUCLEI AREA mm²")
        out.append(("NUCLEI", lambda r: "" if r["nuclei"] is None else str(r["nuclei"][0])))
        out.append(("NUCLEI /mm²", lambda r: "" if r["nuclei"] is None else num(r["nuclei"][1], ".1f")))
    if opts.get("phenotype"):
        covered("phenotype", "PHENOTYPE AREA mm²")
        for c in phe:
            out.append((f"{c} predicted", lambda r, c=c: str(r["phenotypes"][c][0]) if c in r["phenotypes"] else ""))
            out.append((f"{c} predicted /mm²",
                        lambda r, c=c: num(r["phenotypes"][c][1], ".1f") if c in r["phenotypes"] else ""))
            out.append((f"{c} predicted %", lambda r, c=c: num(_share(r["phenotypes"], c), ".2f")))
    if opts.get("cells"):
        for c in cel:
            out.append((f"{c} cells", lambda r, c=c: str(r["cells"][c][0]) if c in r["cells"] else ""))
            out.append((f"{c} /mm²", lambda r, c=c: num(r["cells"][c][1], ".1f") if c in r["cells"] else ""))
            out.append((f"{c} cells %", lambda r, c=c: num(_share(r["cells"], c), ".2f")))
    if nb:
        others = []
        for r in rows:
            others += [c for c in r.get("neighbours", {}) if c not in others]
        for c in others:
            out.append((f"{nb['cls']} to {c}, median µm",
                        lambda r, c=c: num(r.get("neighbours", {}).get(c, (None, None))[0], ".1f")))
            out.append((f"{nb['cls']} with {c} within {nb['within']:g} µm, %",
                        lambda r, c=c: num(r.get("neighbours", {}).get(c, (None, None))[1], ".1f")))
    for key, head in (("area", "AREA RUN"), ("nuclei", "NUCLEI RUN"), ("phenotype", "PHENOTYPE RUN"),
                      ("cells", "CELL SET")):
        if opts.get(key):
            out.append((head, lambda r, key=key: str(r["runs"].get(key, ""))))
    return out


CSV_ONLY = {"FROM µm", "TO µm"}      # for plotting; on screen a band's name already says its distances


def _header(h):
    """A column's title on screen: upper case, the units left as they are (µ in capitals reads as M)."""
    return h.upper().replace("MM²", "mm²").replace("\u039cM", "µm").replace("/PX", "/px")


def _pct(v):
    return None if v is None else v * 100


def _share(by_class, c):
    """Class c's share of the counted points in a row ({class: (count, per mm²)}), in %."""
    total = sum(v[0] for v in by_class.values())
    return 100 * by_class[c][0] / total if c in by_class and total else None


def summary_text(result):
    """One line: how many rows, from how many slides, how long; what was missing."""
    rows, opts = result["rows"], result["opts"]
    n = len(result["slides"])
    parts = [f"{len(rows)} row{'s' * (len(rows) != 1)} from {n} slide{'s' * (n != 1)}"]
    for key, what in (("area", opts.get("area")), ("nuclei", opts.get("nuclei")),
                      ("phenotype", opts.get("phenotype"))):
        if what:
            have = len({r["slide"] for r in rows if key in r["runs"]})
            if have < n:
                parts.append(f"'{what}' on {have} of {n}")
            part = len({r["slide"] for r in rows if key in r.get("covered", {})})
            if part:
                parts.append(f"'{what}' a field of view on {part}")
    for lay in opts.get("layers") or []:
        have = len({r["slide"] for r in rows if r["region"] == lay})
        if have < n:
            parts.append(f"{lay} on {have} of {n}")
    for note, k in (result.get("notes") or {}).items():
        parts.append(f"{note} on {k} of {n}")
    return ", ".join(parts)


def export_csv(result, path):
    """The table as CSV, opening with a few lines of what it is."""
    opts = result["opts"]
    cols = columns(result)
    asked = [("regions", ", ".join(([TISSUE] if opts.get("tissue") else []) + list(opts.get("layers") or [])))]
    if opts.get("area"):
        asked.append(("area classes from", opts["area"]))
    if opts.get("nuclei"):
        asked.append(("nuclei from", opts["nuclei"]))
    if opts.get("phenotype"):
        asked.append(("cell phenotypes from", opts["phenotype"]))
    if opts.get("cells"):
        asked.append(("cells", "each slide's cells"))
    e = opts.get("edge")
    if e:
        asked.append(("around the edge of", e["layer"] + (f", bands every {e['step']:g} µm out to {e['reach']:g} µm"
                                                         if e.get("mode") == "bands" else
                                                         f", margin {e['margin']:g} µm each side")))
        asked.append(("distances", "from the outline where tissue lies beyond it, inside negative"))
    nb = opts.get("neighbours")
    if nb:
        asked.append(("neighbors", f"from {nb['cls']}, within {nb['within']:g} µm"))
    head = [["# DIVA quantification"], ["# DIVA version", branding.APP_VERSION],
            ["# made", time.strftime("%Y-%m-%d %H:%M", time.localtime(result.get("ended") or time.time()))],
            ["# slides", len(result["slides"])]] + [[f"# {k}", v] for k, v in asked] + \
           [["# runs", "each row's run is its analysis ID (Analysis > Analysis runs…)"]]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerows(head)
        w.writerow([h for h, _f in cols])
        for r in result["rows"]:
            w.writerow([f(r) for _h, f in cols])
    return Path(path)


# ---------------------------------------------------------------- the dialog
class QuantifyDialog(PanelDialog):
    """Quantify N slides: the regions and what to measure."""

    def __init__(self, slides, offer, opts=None, parent=None):
        super().__init__(parent)
        opts = dict(opts or {})
        n = len(slides)
        self.setWindowTitle(f"Quantify {n} slide{'s' * (n != 1)}" if n != 1 else f"Quantify {slides[0].name}")
        self.setFixedWidth(440)
        v = QVBoxLayout(self.body)
        v.setContentsMargins(20, 4, 20, 16)
        v.setSpacing(6)
        e, nb = opts.get("edge") or {}, opts.get("neighbours") or {}
        self._classes = offer.get("classes") or {"cells": [], "phenotype": {}}
        v.addWidget(widgets.label("REGIONS", "sectionTitle"))
        self.tissue = QCheckBox(TISSUE)
        self.tissue.setToolTip(f"{TISSUE}\nThe stained tissue, found by its color")
        self.tissue.setChecked(opts.get("tissue", True))
        v.addWidget(self.tissue)
        self.layers = []
        self.edge_row = self._edge_row(e)
        want = {_cf(x) for x in opts.get("layers") or []}
        self._edge_layer = e.get("layer")
        for name, k in offer["layers"]:
            c = QCheckBox(f"{name}" + (f"  ({k} of {n} slides)" if k < n else ""))
            c.setToolTip(f"{name}\nThe annotation layer of that name on each slide")
            c.setChecked(_cf(name) in want)
            c.layer = name
            v.addWidget(c)
            # its own "Split by edge"; one layer at a time is split
            c.split = QComboBox()
            for text, mode in (("No", None), ("Margin and core", "margin"), ("Bands", "bands")):
                c.split.addItem(text, mode)
            c.split.setToolTip("Split by edge\nMeasure in bands by distance from this layer's outline")
            if e and _cf(e.get("layer") or "") == _cf(name) and c.isChecked():
                c.split.setCurrentIndex(max(0, c.split.findData(e.get("mode", "margin"))))
            c.sub = QWidget()
            h = QHBoxLayout(c.sub)
            h.setContentsMargins(26, 0, 0, 2)
            h.setSpacing(8)
            lab = widgets.label("Split by edge", "dim")
            lab.setMinimumWidth(88)
            h.addWidget(lab)
            h.addWidget(c.split, 1)
            v.addWidget(c.sub)
            c.slot = QVBoxLayout()                  # where the µm settings go when this is the split layer
            v.addLayout(c.slot)
            c.toggled.connect(lambda _on: self._spatial_update())
            c.toggled.connect(self._update)
            c.split.currentIndexChanged.connect(lambda _i, c=c: self._split_picked(c))
            self.layers.append(c)
        if not offer["layers"]:
            v.addWidget(widgets.label("No annotation layers on these slides", "dim"))
        self.tissue.toggled.connect(self._update)
        v.addSpacing(6)
        v.addWidget(widgets.label("MEASURE", "sectionTitle"))
        self.area = self._combo(v, "Area classes", offer["area"], opts.get("area"), n,
                                "Area classes\nArea and share per class, from the newest run")
        self.nuclei = self._combo(v, "Nuclei", offer["nuclei"], opts.get("nuclei"), n,
                                  "Nuclei\nCount and per mm², from the newest run")
        self.phenotype = self._combo(v, "Phenotypes", offer.get("phenotype", []), opts.get("phenotype"), n,
                                     "Cell phenotypes\nCount, share and per mm² per class, from the newest run")
        src = nb.get("source")
        self.near_ph = self._near_row(v, nb if src == "phenotype" else {})
        self.cells = QCheckBox("Cells by class" + (f"  ({offer['cells']} of {n} slides)" if 0 < offer["cells"] < n
                                                   else ""))
        self.cells.setToolTip("Cells by class\nThe dots in Label: count, share and per mm²" if offer["cells"] > 0
                              else "Cells by class\nNo labeled cells on these slides")
        self.cells.setEnabled(offer["cells"] > 0)
        self.cells.setChecked(bool(opts.get("cells")) and offer["cells"] > 0)
        v.addWidget(self.cells)
        self.near_cells = self._near_row(v, nb if src == "cells" else {})
        self.phenotype.currentIndexChanged.connect(lambda _i: self._spatial_update())
        self.cells.toggled.connect(lambda _on: self._spatial_update())
        for row, other in ((self.near_ph, self.near_cells), (self.near_cells, self.near_ph)):
            row.combo.currentIndexChanged.connect(lambda _i, row=row, other=other: self._near_picked(row, other))
        self._spatial_update()
        self.problem = widgets.label("", "dim")
        theme.styled(self.problem, "color: @WARN;")
        v.addWidget(self.problem)
        v.addSpacing(4)
        buttons, self.ok, _cancel = _buttons(self, "Quantify")
        v.addLayout(buttons)
        self._update()

    @staticmethod
    def _spin(value, lo, hi, tip):
        s = QSpinBox()
        s.setRange(lo, hi)
        s.setSuffix(" µm")
        s.setValue(int(value))
        s.setToolTip(tip)
        s.setFixedWidth(96)
        return s

    def _edge_row(self, e):
        """The µm settings of Split by edge: one set, shown under the layer that is split."""
        box = QWidget()
        g = QGridLayout(box)
        g.setContentsMargins(122, 0, 0, 2)
        g.setHorizontalSpacing(8)
        g.setVerticalSpacing(6)
        g.setColumnStretch(2, 1)
        self.margin = self._spin(e.get("margin", 500), 10, 5000, "Margin\nHow far it reaches on each side of the edge")
        self.step = self._spin(e.get("step", 50), 10, 1000, "Every\nHow wide each band is")
        self.reach = self._spin(e.get("reach", 500), 10, 5000, "Out to\nHow far the bands go, inside and outside")
        self.margin_rows = [widgets.label("Each side", "dim"), self.margin]
        self.bands_rows = [widgets.label("Every", "dim"), self.step, widgets.label("Out to", "dim"), self.reach]
        g.addWidget(self.margin_rows[0], 0, 0)
        g.addWidget(self.margin, 0, 1)
        g.addWidget(self.bands_rows[0], 1, 0)
        g.addWidget(self.step, 1, 1)
        g.addWidget(self.bands_rows[2], 2, 0)
        g.addWidget(self.reach, 2, 1)
        box.hide()
        return box

    def _near_row(self, v, nb):
        """Neighbors, under the cells it is measured from: a class, and once one is picked, how close counts."""
        box = QWidget()
        g = QGridLayout(box)
        g.setContentsMargins(26, 0, 0, 2)
        g.setHorizontalSpacing(8)
        g.setVerticalSpacing(6)
        lab = widgets.label("Neighbors", "dim")
        lab.setMinimumWidth(88)
        g.addWidget(lab, 0, 0)
        box.combo = QComboBox()
        box.combo.setToolTip("Neighbors\nFrom one cell class to the nearest cell of each other class")
        g.addWidget(box.combo, 0, 1, 1, 2)
        box.within = self._spin(nb.get("within", 20), 1, 5000, "Within\nHow close counts as a neighbor")
        box.within_label = widgets.label("Within", "dim")
        g.addWidget(box.within_label, 1, 0)
        g.addWidget(box.within, 1, 1)
        g.setColumnStretch(2, 1)
        box.want = nb.get("cls")
        v.addWidget(box)
        return box

    def _split_picked(self, c):
        if c.split.currentData():                   # one layer is split at a time
            for o in self.layers:
                if o is not c and o.split.currentData():
                    o.split.blockSignals(True)
                    o.split.setCurrentIndex(0)
                    o.split.blockSignals(False)
        self._spatial_update()

    def _near_picked(self, row, other):
        if row.combo.currentData():                 # neighbors come from one set of cells at a time
            other.combo.blockSignals(True)
            other.combo.setCurrentIndex(0)
            other.combo.blockSignals(False)
        self._spatial_update()

    def _split_layer(self):
        return next((c for c in self.layers if c.isChecked() and c.split.currentData()), None)

    def _spatial_update(self):
        split = self._split_layer()
        for c in self.layers:
            c.sub.setVisible(c.isChecked())
        if split is not None:
            split.slot.addWidget(self.edge_row)
            bands_on = split.split.currentData() == "bands"
            for x in self.margin_rows:
                x.setVisible(not bands_on)
            for x in self.bands_rows:
                x.setVisible(bands_on)
        self.edge_row.setVisible(split is not None)
        ph = self.phenotype.currentData()
        cells = self.cells.isChecked() and self.cells.isEnabled()
        for row, names in ((self.near_ph, self._classes["phenotype"].get(ph, []) if ph else []),
                           (self.near_cells, self._classes["cells"] if cells else [])):
            c = row.combo
            want = c.currentData() or row.want
            c.blockSignals(True)
            c.clear()
            c.addItem("None", None)
            for name in names:
                c.addItem(name, name)
            c.setCurrentIndex(max(0, c.findData(want)) if want else 0)
            c.blockSignals(False)
            if c.currentData():
                row.want = None
            row.setVisible(bool(names))
            row.within.setVisible(bool(c.currentData()))
            row.within_label.setVisible(bool(c.currentData()))
        if self.isVisible():
            self.layout().activate()
            self.adjustSize()

    def _combo(self, v, name, items, current, n, tip):
        row = QHBoxLayout()
        row.setSpacing(8)
        lab = widgets.label(name)
        lab.setMinimumWidth(96)
        row.addWidget(lab)
        c = QComboBox()
        c.addItem("None", None)
        for title, k in items:
            c.addItem(title + (f"  ({k} of {n} slides)" if k < n else ""), title)
        i = c.findData(current) if current else 0
        c.setCurrentIndex(max(0, i))
        c.setEnabled(bool(items))
        c.setToolTip(tip if items else f"{name}\nNo such results on these slides yet")
        row.addWidget(c, 1)
        v.addLayout(row)
        return c

    def _update(self):
        ok = self.tissue.isChecked() or any(c.isChecked() for c in self.layers)
        self.problem.setText("" if ok else "Pick a region")
        self.ok.setEnabled(ok)

    def values(self):
        out = {"tissue": self.tissue.isChecked(), "layers": [c.layer for c in self.layers if c.isChecked()],
               "area": self.area.currentData(), "nuclei": self.nuclei.currentData(),
               "phenotype": self.phenotype.currentData(),
               "cells": self.cells.isChecked() and self.cells.isEnabled()}
        split = self._split_layer()
        if split is not None:
            out["edge"] = {"layer": split.layer, "mode": split.split.currentData(),
                           "margin": self.margin.value(), "step": self.step.value(), "reach": self.reach.value()}
        for source, row in (("phenotype", self.near_ph), ("cells", self.near_cells)):
            if row.combo.currentData():
                out["neighbours"] = {"source": source, "cls": row.combo.currentData(), "within": row.within.value()}
        return out


# ---------------------------------------------------------------- the result window
class QuantifyWindow(PanelDialog):
    """The table, one row per slide and region; Export CSV…."""

    def __init__(self, result, parent=None, show_region=None):
        super().__init__(parent, resizable=True)
        self.result = result
        self.show_region = show_region
        self.setWindowTitle("Quantification")
        self.setModal(False)
        self.resize(900, 420)
        v = QVBoxLayout(self.body)
        v.setContentsMargins(14, 4, 14, 14)
        v.setSpacing(8)
        self.count = widgets.label(summary_text(result), "dim", wrap=True)
        v.addWidget(self.count)
        cols = [c for c in columns(result) if c[0] not in CSV_ONLY]
        self.table = widgets.data_table(QTreeWidget())
        self.table.setHeaderLabels([_header(h) for h, _f in cols])
        self.table.setRootIsDecorated(False)
        self.table.setIndentation(0)
        self.table.setSortingEnabled(False)
        for r in result["rows"]:
            it = QTreeWidgetItem([f(r) for _h, f in cols])
            for i in range(2, len(cols)):
                it.setTextAlignment(i, Qt.AlignRight | Qt.AlignVCenter)
            self.table.addTopLevelItem(it)
        hd = self.table.header()
        hd.setSectionResizeMode(QHeaderView.ResizeToContents)
        if show_region is not None:
            self.table.setToolTip("Double-click a row to see its region on the slide")
            self.table.itemDoubleClicked.connect(self._double)
        v.addWidget(self.table, 1)
        row = QHBoxLayout()
        self.export_btn = widgets.button("Export CSV…")
        self.export_btn.clicked.connect(self.export)
        self.export_btn.setEnabled(bool(result["rows"]))
        row.addWidget(self.export_btn)
        row.addStretch()
        close = widgets.button("Close", primary=True)
        close.clicked.connect(self.close)
        row.addWidget(close)
        v.addLayout(row)

    def _double(self, item):
        self.show_region(self.result["rows"][self.table.indexOfTopLevelItem(item)])

    def export(self, path=None):
        from . import dialogs
        if path is None:
            last = dialogs.settings().value("quantify/folder", "")       # (where it saved before 0.20)
            name = time.strftime("DIVA quantification %Y-%m-%d %H%M.csv")
            path = dialogs.save_file(self, "Export CSV", "csv", name, "CSV (*.csv)", default=last or None)
            if not path:
                return None
        p = export_csv(self.result, path)
        self.count.setText(f"Saved {p.name}")
        sessionlog.log("job", f"quantification exported: {p}")
        from . import exports
        exports.record("Quantify CSV", f"{len(self.result['rows'])} rows", [p], self.result.get("slides") or [])
        return p


# ---------------------------------------------------------------- the main window's side
class QuantifyHost:
    """What the main window asks: Quantify N slides… (the dialog, then a queued job), the result window."""

    def __init__(self, w):
        self.w = w
        self.window = None
        self.tissue_of = None          # (the checks: a stand-in for features.tissue_mask)

    def _opts(self):
        from . import dialogs
        try:
            return json.loads(dialogs.settings().value("quantify/options", "{}") or "{}")
        except Exception:
            return {}

    def ask(self, slides):
        """The dialog for `slides`, then the job."""
        w = self.w
        slides = list(slides)
        if not slides:
            w.notify("Select slides first", 2500)
            return None
        dlg = QuantifyDialog(slides, choices(w, slides), self._opts(), w)
        if not dlg.exec():
            return None
        opts = dlg.values()
        from . import dialogs
        dialogs.settings().setValue("quantify/options", json.dumps(opts))
        return self.queue(slides, opts)

    def queue(self, slides, opts):
        """The quantification of `slides` with `opts`, queued (after the dialog, or a saved job asked for again)."""
        w = self.w
        slides = list(slides)
        n = len(slides)
        sessionlog.log("job", f"quantify asked: {n} slides, {json.dumps(opts)}")
        return w.queue_job("quantify", f"Quantify {n} slide{'s' * (n != 1)}", slides,
                           lambda: self._launch(slides, opts),
                           open_result=lambda j: self.show(j.result),
                           spec={"how": "quantify", "slides": [w._cell_key(s) for s in slides], "options": opts})

    def _launch(self, slides, opts):
        job = QuantifyJob(gather(self.w, slides, opts), opts, self.tissue_of)
        job.finished.connect(self._done)
        return job

    def _done(self, result):
        sessionlog.log("job", f"quantify finished: {summary_text(result)} in {result['secs']:.1f} s")
        self.show(result)

    def show(self, result):
        if result is None:
            return
        if self.window is not None:
            self.window.close()
        self.window = QuantifyWindow(result, self.w, self.show_region)
        self.window.show()
        self.window.raise_()

    def show_region(self, row):
        """Open the row's slide, fitted, with the row's region outlined (nothing is saved)."""
        from .viewer import DATABASE, folder_slides
        w = self.w
        s = next((s for n in DATABASE for s in folder_slides(n) if w._cell_key(s) == row.get("key")), None)
        if s is None:
            w.notify(f"{row['slide']} is no longer in the database", 4000)
            return
        w.open_slide(s)
        if w.viewer.slide is not s:
            return
        geoms = row.get("outline") or []
        w.viewer.set_region_outline(geoms)
        w.viewer.setFocus()
        if geoms:
            x0, y0, x1, y1 = shapely.total_bounds(geoms)
            pad = 0.08 * max(x1 - x0, y1 - y0)
            w.viewer.zoom_to_rect(QRectF(x0 - pad, y0 - pad, x1 - x0 + 2 * pad, y1 - y0 + 2 * pad))
            w.notify(row["region"], 4000)
        elif row["region"] != TISSUE:
            w.notify(f"{row['region']}: no tissue at this distance on this slide", 4000)
