"""Analysis runs: every run of a model, a nucleus detector or PCA colors on a slide, kept in DIVA's database with
a permanent analysis ID (1, 2, 3, ..., never reused), how it was made (its record), what it found (its summary)
and its objects. The Review tab lists a slide's finished runs; Analysis > Analysis runs lists every run, running and
failed ones too.

Tables (in the AnnotationStore's file, written by its writer thread):
- analysis_runs: id, slide (key), kind ("area", "nuclei", "pca"), title, status ("running", "done", "failed",
  "cancelled"), message, started, ended, record (JSON), summary (JSON), map_id (feature_maps row: the overlay
  picture of an area or PCA run), deleted_version.
- analysis_objects: run, data (an .npz of columns, one row per object; see area_stats / nuclei_stats).

Objects of an area run are the connected pieces (8-connected) of each class in its class map, numbered 1, 2, ...
by class and then by OpenCV's labeling order, so a piece can be found again from the map alone (object_at).
Objects of a nucleus run are its nuclei."""
import csv
import io
import json
import time
from pathlib import Path

import cv2
import numpy as np

from . import branding

_SCHEMA = """
CREATE TABLE IF NOT EXISTS analysis_runs (
    id INTEGER PRIMARY KEY, slide TEXT NOT NULL, kind TEXT, title TEXT, status TEXT, message TEXT,
    started REAL, ended REAL, record TEXT, summary TEXT, map_id INTEGER, deleted_version INTEGER);
CREATE INDEX IF NOT EXISTS analysis_runs_slide ON analysis_runs (slide, deleted_version);
CREATE TABLE IF NOT EXISTS analysis_objects (run INTEGER PRIMARY KEY, data BLOB);
"""
KINDS = {"area": "Area", "nuclei": "Nuclei", "phenotype": "Cell phenotypes", "pca": "PCA", "clusters": "Clusters", "similar": "Similar",
         "prediction": "Prediction"}
AREA_KINDS = ("area", "clusters")          # a class map with pieces as objects (summary, objects, make layers)
POINT_KINDS = ("nuclei", "phenotype")
PICTURE_KINDS = ("pca", "similar", "prediction")   # only a picture over the slide (no objects)
STATUS = {"running": "Running", "done": "Done", "failed": "Failed", "cancelled": "Canceled"}


class RunStore:
    """The runs, kept in memory as well (the list is read often; the writer thread writes in the background).
    `listeners`: f() after any change. Opening a database from before runs existed removes its old results
    (every feature map) once, after a full copy (annotations.before-runs.sqlite); a run left "running" by a
    DIVA that didn't close normally is marked failed."""

    def __init__(self, store):
        self.store = store
        db = store.db
        db.executescript(_SCHEMA)
        self.cleared = 0
        if db.execute("SELECT value FROM meta WHERE key='runs'").fetchone() is None:
            self.cleared = self._clear_old_results()
            db.execute("INSERT OR REPLACE INTO meta VALUES ('runs', 1)")
        db.execute("UPDATE analysis_runs SET status='failed', message='DIVA closed while it ran', ended=started "
                   "WHERE status='running'")
        rows = db.execute("SELECT id, slide, kind, title, status, message, started, ended, record, summary, map_id "
                          "FROM analysis_runs WHERE deleted_version IS NULL ORDER BY id").fetchall()
        self._runs = {}
        for i, sl, kind, title, st, msg, t0, t1, rec, summ, mid in rows:
            self._runs[i] = {"id": i, "slide": sl, "kind": kind, "title": title, "status": st, "message": msg or "",
                             "started": t0, "ended": t1, "record": json.loads(rec or "{}"),
                             "summary": json.loads(summ) if summ else None, "map_id": mid}
        self._next = (db.execute("SELECT max(id) FROM analysis_runs").fetchone()[0] or 0) + 1
        self._objects = {}                        # run id -> columns (runs made this session, and ones read)
        self.listeners = []

    def _clear_old_results(self):
        """Every result made before runs existed, removed (a full copy of the database first). Returns how many."""
        db = self.store.db
        n = db.execute("SELECT count(*) FROM feature_maps").fetchone()[0]
        if not n:
            return 0
        path = self.store.path
        backup = path.with_name(path.stem + ".before-runs" + path.suffix)
        if not backup.exists():
            import sqlite3
            dst = sqlite3.connect(str(backup))
            try:
                db.backup(dst)
            finally:
                dst.close()
        db.execute("DELETE FROM feature_maps")
        return int(n)

    def _changed(self):
        for f in list(self.listeners):
            f()

    # ---- writing
    def start(self, slide_key, kind, title, record):
        """A new run, "running" from now on: returns it (a dict; its "id" is its analysis ID)."""
        rid, self._next = self._next, self._next + 1
        r = {"id": rid, "slide": slide_key, "kind": kind, "title": title, "status": "running", "message": "",
             "started": time.time(), "ended": None, "record": dict(record), "summary": None, "map_id": None}
        self._runs[rid] = r
        self.store.submit([("INSERT INTO analysis_runs (id, slide, kind, title, status, message, started, record) "
                            "VALUES (?,?,?,?,?,?,?,?)", (rid, slide_key, kind, title, "running", "", r["started"],
                                                          json.dumps(r["record"])))], versioned=False)
        self._changed()
        return r

    def finish(self, rid, summary=None, objects=None, map_id=None, record=None):
        """The run is done: what it found (`summary`, JSON-able), its objects (columns) and its overlay picture's
        feature_maps row; `record`: more of how it was made (merged in)."""
        r = self._runs[rid]
        if record:
            r["record"].update(record)
        r.update(status="done", ended=time.time(), summary=summary, map_id=map_id)
        ops = [("UPDATE analysis_runs SET status='done', ended=?, summary=?, map_id=?, record=? WHERE id=?",
                (r["ended"], json.dumps(summary) if summary is not None else None, map_id,
                 json.dumps(r["record"]), rid))]
        if objects is not None:
            self._objects[rid] = objects
            buf = io.BytesIO()
            np.savez(buf, **objects)
            ops.append(("INSERT OR REPLACE INTO analysis_objects (run, data) VALUES (?,?)", (rid, buf.getvalue())))
        self.store.submit(ops, versioned=False)
        self._changed()

    def restyle(self, rid, summary, objects=None):
        """A clusters run after its clustering's names, colors or merges changed: the same map, its summary (and
        objects, after a merge) told again."""
        r = self._runs.get(rid)
        if r is None:
            return
        r["summary"] = summary
        ops = [("UPDATE analysis_runs SET summary=? WHERE id=?", (json.dumps(summary), rid))]
        if objects is not None:
            self._objects[rid] = objects
            buf = io.BytesIO()
            np.savez(buf, **objects)
            ops.append(("INSERT OR REPLACE INTO analysis_objects (run, data) VALUES (?,?)", (rid, buf.getvalue())))
        self.store.submit(ops, versioned=False)
        self._changed()

    def save_objects(self, rid, objects):
        """A run's objects with columns added after it was made (shape numbers), written to the database."""
        self._objects[rid] = objects
        if self.store.readonly:
            return
        buf = io.BytesIO()
        np.savez(buf, **objects)
        self.store.submit([("INSERT OR REPLACE INTO analysis_objects (run, data) VALUES (?,?)", (rid, buf.getvalue()))],
                          versioned=False)

    def fail(self, rid, message, cancelled=False):
        r = self._runs.get(rid)
        if r is None:
            return
        st = "cancelled" if cancelled else "failed"
        r.update(status=st, ended=time.time(), message=message or "")
        self.store.submit([("UPDATE analysis_runs SET status=?, ended=?, message=? WHERE id=?",
                            (st, r["ended"], r["message"], rid))], versioned=False)
        self._changed()

    def delete(self, rid):
        """A run (and its overlay picture) marked deleted; its ID is never handed out again."""
        r = self._runs.pop(rid, None)
        if r is None:
            return
        self._objects.pop(rid, None)
        ops = [("UPDATE analysis_runs SET deleted_version=1 WHERE id=?", (rid,))]
        if r.get("map_id") is not None:
            ops.append(("UPDATE feature_maps SET deleted_version=1 WHERE id=?", (r["map_id"],)))
        self.store.submit(ops, versioned=False)
        self._changed()

    def restore(self, r):
        """Bring back a run that delete() marked deleted (`r`: the run as it was)."""
        self._runs[r["id"]] = r
        self._runs = dict(sorted(self._runs.items()))
        ops = [("UPDATE analysis_runs SET deleted_version=NULL WHERE id=?", (r["id"],))]
        if r.get("map_id") is not None:
            ops.append(("UPDATE feature_maps SET deleted_version=NULL WHERE id=?", (r["map_id"],)))
        self.store.submit(ops, versioned=False)
        self.store.flush()
        self._changed()

    def forget(self, keys):
        """Slides deleted for good: their runs are gone from the database; drop them here too."""
        gone = [i for i, r in self._runs.items() if r["slide"] in keys]
        for i in gone:
            del self._runs[i]
            self._objects.pop(i, None)
        if gone:
            self._changed()

    # ---- reading
    def get(self, rid):
        return self._runs.get(rid)

    def all(self):
        """Every run, newest first."""
        return sorted(self._runs.values(), key=lambda r: -r["id"])

    def for_slide(self, slide_key, done=True):
        """A slide's runs, newest first (only finished ones with `done`)."""
        return [r for r in self.all() if r["slide"] == slide_key and (not done or r["status"] == "done")]

    def objects(self, rid):
        """A run's objects (columns), or None."""
        if rid not in self._objects:
            self.store.flush()
            with self.store.snapshot():
                row = self.store.db.execute("SELECT data FROM analysis_objects WHERE run=?", (rid,)).fetchone()
            if row is None:
                return None
            z = np.load(io.BytesIO(row[0]))
            self._objects[rid] = {k: z[k] for k in z.files}
        return self._objects[rid]


# ---------------------------------------------------------------- what a run found
def unit(mpp):
    return "µm²" if mpp else "px²"


def area_stats(cells, px, slide_mpp, classes, shapes=True):
    """An area run's summary and objects from its class map (`cells` (h, w) uint8, 255: no class; `px` level-0 px
    per map cell). Areas in µm² (px² without a pixel size). Objects: cls, label (OpenCV's label of the piece in its
    class's mask), area, cx, cy (center, level-0 px), bx, by, bw, bh (box, map cells). `shapes`: the shape numbers
    too, the slow part; without them the Review tab works them out in the background when the run is looked at."""
    a1 = float(px * slide_mpp) ** 2 if slide_mpp else float(px) ** 2     # one map cell
    cols = {k: [] for k in ("cls", "label", "area", "cx", "cy", "bx", "by", "bw", "bh")}
    out_classes, total = [], 0.0
    for k, c in enumerate(classes):
        mask = (cells == k).astype(np.uint8)
        n, _lab, st, cen = cv2.connectedComponentsWithStats(mask, connectivity=8)
        cnt = st[1:, cv2.CC_STAT_AREA].astype(np.float64)
        area = float(cnt.sum()) * a1
        total += area
        out_classes.append({"name": c["name"], "color": c["color"], "area": area, "objects": int(n - 1)})
        cols["cls"].append(np.full(n - 1, k, np.uint8))
        cols["label"].append(np.arange(1, n, dtype=np.int32))
        cols["area"].append(cnt * a1)
        cols["cx"].append(((cen[1:, 0] + 0.5) * px).astype(np.float32))
        cols["cy"].append(((cen[1:, 1] + 0.5) * px).astype(np.float32))
        for key, s in (("bx", cv2.CC_STAT_LEFT), ("by", cv2.CC_STAT_TOP), ("bw", cv2.CC_STAT_WIDTH),
                       ("bh", cv2.CC_STAT_HEIGHT)):
            cols[key].append(st[1:, s].astype(np.int32))
    for c in out_classes:
        c["share"] = c["area"] / total if total else 0.0
    objs = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in cols.items()}
    if shapes:
        objs.update(shape_columns(cells, objs, px, slide_mpp))
    return {"unit": unit(slide_mpp), "total": total, "classes": out_classes}, objs


def nuclei_stats(x, y, score, slide_mpp, tissue_area, name="Nucleus", color="#4fc3c8"):
    """A nucleus run's summary and objects: one class; `tissue_area` the tissue searched (µm², px² without a
    pixel size). Objects: cls, cx, cy (level-0 px), score."""
    n = int(len(x))
    objs = {"cls": np.zeros(n, np.uint8), "cx": np.asarray(x, np.float32), "cy": np.asarray(y, np.float32),
            "score": np.asarray(score, np.float32)}
    return {"unit": unit(slide_mpp), "total": float(tissue_area),
            "classes": [{"name": name, "color": color, "count": n, "objects": n}]}, objs


def phenotype_stats(x, y, prob, classes, cutoff=None):
    """A phenotype run from class probabilities; `cutoff` (class index, fraction) for two classes, see
    phenotype.call."""
    from .phenotype import call
    labels, score = call(prob, cutoff)
    return label_stats(x, y, labels, score, classes)


def label_stats(x, y, labels, score, classes):
    """A phenotype run (summary, objects) from each point's class and score."""
    labels = np.asarray(labels, np.uint8)
    counts = np.bincount(labels, minlength=len(classes))
    summary = {"total": len(labels), "classes": [
        {"name": c["name"], "color": c["color"], "count": int(n), "objects": int(n),
         "share": float(n) / max(1, len(labels))} for c, n in zip(classes, counts)]}
    return summary, {"cls": labels, "cx": x, "cy": y, "score": np.asarray(score, np.float32)}


SHAPE_KEYS = ("perim", "circ", "solidity", "aspect", "length", "width", "feret", "eqdiam", "holes")   # (shapestats)
SHAPE_NAMES = {"perim": "perimeter", "circ": "circularity", "solidity": "solidity", "aspect": "aspect ratio",
               "length": "length", "width": "width", "feret": "max feret diameter", "eqdiam": "equivalent diameter",
               "holes": "holes"}
SHAPE_UNITS = {k: ((lambda pos: f" ({pos})") if k in ("perim", "length", "width", "feret", "eqdiam") else (lambda pos: ""))
               for k in SHAPE_KEYS}


def object_polygons(cells, objs, px):
    """Each area object's outline as a shapely polygon (holes included) in level-0 px, from the class map: the contour of
    its cells, a little simplified (a staircase of map cells is not the tissue's edge), then moved out half a cell to
    the cells' edges, so a single cell is a square and a rectangle comes out exact. A small object is traced on a copy
    enlarged 4 times, so it keeps its shape; a big one on the map itself, where the difference is negligible."""
    import shapely
    from shapely.geometry import Polygon
    out, grow = [], []
    cache = {}
    for i in range(len(objs["cls"])):
        m, (bx, by) = object_mask(cells, objs, i, cache)
        m = np.pad(m.astype(np.uint8), 1)
        k = 4 if m.size <= 250_000 else 1
        if k > 1:
            m = cv2.resize(m, None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)
        found, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)

        def ring(c):
            eps = min(1.0 * k, 0.05 * cv2.arcLength(c, True))
            a = cv2.approxPolyDP(c, eps, True).reshape(-1, 2).astype(np.float64)
            if len(a) < 3:
                a = c.reshape(-1, 2).astype(np.float64)
            return ((a + 0.5) / k - 1 + [bx, by]) * px            # (cells' centers -> level-0 px)
        hier = hier[0] if hier is not None else []
        outer = [j for j in range(len(found)) if hier[j][3] == -1]
        g = None
        for j in outer[:1]:
            holes = [ring(found[h]) for h in range(len(found)) if hier[h][3] == j and len(found[h]) >= 3]
            if len(found[j]) >= 3:
                g = Polygon(ring(found[j]), [h for h in holes if len(h) >= 3])
        if g is None or g.is_empty:                                   # (cannot happen for a real object)
            g = Polygon([(bx * px, by * px), ((bx + 1) * px, by * px), ((bx + 1) * px, (by + 1) * px)])
        out.append(g)
        grow.append(0.5 / k * px)
    a = np.empty(len(out), dtype=object)          # all at once: shapely lets other threads run meanwhile
    a[:] = out
    bad = ~shapely.is_valid(a)
    a[bad] = shapely.make_valid(a[bad])
    return list(shapely.buffer(a, np.array(grow), join_style="mitre"))


def shape_columns(cells, objs, px, slide_mpp, keys=SHAPE_KEYS):
    """The shape numbers (shapestats) of an area run's objects, {key: array}: lengths in µm (px without a pixel size),
    the others as they are. Worked out from the objects' outlines (object_polygons)."""
    from . import shapestats
    s = float(slide_mpp) if slide_mpp else 1.0
    got = shapestats.compute(object_polygons(cells, objs, px), keys)
    return {k: (v * s if shapestats.BY_KEY[k].kind == "len" else v) for k, v in got.items()}


def object_at(cells, objs, px, x, y, cache):
    """The area run's object under level-0 (x, y): its index in `objs`, or None. `cache` (a dict kept by the
    caller): one class's labeled mask at a time."""
    r, c = int(y // px), int(x // px)
    if not (0 <= r < cells.shape[0] and 0 <= c < cells.shape[1]):
        return None
    k = int(cells[r, c])
    if k == 255:
        return None
    lab = class_labels(cells, k, cache)
    L = int(lab[r, c])
    hit = np.flatnonzero((objs["cls"] == k) & (objs["label"] == L))
    return int(hit[0]) if len(hit) else None


def class_labels(cells, k, cache):
    if cache.get("k") != (id(cells), k):
        _n, lab, _st, _c = cv2.connectedComponentsWithStats((cells == k).astype(np.uint8), connectivity=8)
        cache.clear()
        cache.update(k=(id(cells), k), lab=lab)
    return cache["lab"]


def object_mask(cells, objs, i, cache):
    """An area object's mask in its box (map cells) and the box's corner (column, row)."""
    k, L = int(objs["cls"][i]), int(objs["label"][i])
    bx, by, bw, bh = (int(objs[n][i]) for n in ("bx", "by", "bw", "bh"))
    lab = class_labels(cells, k, cache)
    return (lab[by:by + bh, bx:bx + bw] == L), (bx, by)


# ---------------------------------------------------------------- the record: how a run was made
def slide_record(slide):
    p = Path(str(getattr(slide, "path", "") or ""))
    rec = {"name": slide.name, "path": str(p), "width": int(slide.width), "height": int(slide.height),
           "mpp": getattr(slide, "mpp", None)}
    try:
        known = getattr(slide, "file_stat", None)           # (read when it was opened: no waiting for the drive)
        size, changed = known or (lambda st: (st.st_size, st.st_mtime))(p.stat())
        rec.update(file_size=size, file_modified=changed)
    except OSError:
        pass
    return rec


class LayerArea(tuple):
    """Where a run is limited to an annotation layer's shapes. It is the shapes' bounding box (level-0 x, y, w, h),
    so everything that takes a rectangle takes it; `inside` and `grid` then keep only what is in the shapes."""

    def __new__(cls, box, shape, layer):
        area = super().__new__(cls, box)
        area.shape, area.layer = shape, layer
        return area

    def inside(self, x, y):
        """Which points (level-0 px) are in the shapes."""
        import shapely
        shapely.prepare(self.shape)
        return shapely.contains_xy(self.shape, np.asarray(x, float), np.asarray(y, float))

    def grid(self, size, px):
        """Which cells of a (rows, cols) map over the box, `px` level-0 px each, have their center in the shapes."""
        rows, cols = size
        x = self[0] + (np.arange(cols) + .5) * px
        out = np.zeros(size, bool)
        for r in range(rows):
            out[r] = self.inside(x, np.full(cols, self[1] + (r + .5) * px))
        return out


def base_record(slide, region=None):
    record = {"diva": branding.APP_VERSION, "slide": slide_record(slide)}
    if region is not None:
        record["region"] = list(region)
    if isinstance(region, LayerArea):
        record["layer"] = region.layer
    return record


# ---------------------------------------------------------------- CSV
def export_csv(run, objs, folder, slide_name):
    """Two files in `folder`: '<slide> run <id> summary.csv' and '... objects.csv' (each opening with a few lines
    of what it is). Returns their paths."""
    folder = Path(folder)
    stem = f"{Path(slide_name).stem} run {run['id']}"
    rec, summ = run.get("record") or {}, run.get("summary") or {}
    u = summ.get("unit", "µm²")
    head = [["# analysis", run["id"]], ["# slide", slide_name], ["# type", KINDS.get(run["kind"], run["kind"])],
            ["# made with", run.get("title", "")], ["# finished", time.strftime("%Y-%m-%d %H:%M", time.localtime(
                run.get("ended") or run["started"]))], ["# resolution µm/px", rec.get("mpp", "")]]
    if rec.get("region") is not None:
        x, y, w, h = rec["region"]
        head.append(["# scope", f"Field of view, x={x}, y={y}, width={w}, height={h} (slide pixels)"])
    paths = []
    p = folder / f"{stem} summary.csv"
    with open(p, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerows(head)
        if run["kind"] == "phenotype":
            w.writerow(["class", "nuclei", "share"])
            for c in summ.get("classes", []):
                w.writerow([c["name"], c["count"], f"{c['share']:.6f}"])
        elif run["kind"] == "nuclei":
            area_name = "field of view" if rec.get("region") is not None else "tissue searched"
            w.writerow(["class", "nuclei", f"{area_name} ({u})"])
            for c in summ.get("classes", []):
                w.writerow([c["name"], c["count"], f"{summ.get('total', 0):.2f}"])
        else:
            w.writerow(["class", f"area ({u})", "share", "objects"])
            for c in summ.get("classes", []):
                w.writerow([c["name"], f"{c['area']:.2f}", f"{c['share']:.6f}", c["objects"]])
            w.writerow(["total", f"{summ.get('total', 0):.2f}", "1", sum(c["objects"] for c in summ.get("classes", []))])
    paths.append(p)
    if objs is not None:
        names = [c["name"] for c in summ.get("classes", [])]
        mpp = (rec.get("slide") or {}).get("mpp")
        q = folder / f"{stem} objects.csv"
        with open(q, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerows(head)
            pos = "µm" if mpp else "px"
            cols = [k for k in SHAPE_KEYS if k in objs] if run["kind"] not in POINT_KINDS else []
            if run["kind"] in POINT_KINDS:
                w.writerow(["object", "class", f"x ({pos})", f"y ({pos})", "score"])
            else:
                w.writerow(["object", "class", f"area ({u})"] + [f"{SHAPE_NAMES[k]}{SHAPE_UNITS[k](pos)}" for k in cols]
                           + [f"x ({pos})", f"y ({pos})"])
            s = float(mpp or 1.0)
            for i in range(len(objs["cls"])):
                k = int(objs["cls"][i])
                row = [i + 1, names[k] if k < len(names) else k]
                if run["kind"] not in POINT_KINDS:
                    row.append(f"{float(objs['area'][i]):.2f}")
                    row += [f"{float(objs[k][i]):.4g}" if k in ("circ", "solidity", "aspect") else
                            f"{float(objs[k][i]):.0f}" if k == "holes" else f"{float(objs[k][i]):.2f}" for k in cols]
                row += [f"{float(objs['cx'][i]) * s:.2f}", f"{float(objs['cy'][i]) * s:.2f}"]
                if run["kind"] in POINT_KINDS:
                    row.append(f"{float(objs['score'][i]):.3f}")
                w.writerow(row)
        paths.append(q)
    return paths
