"""Aligning serial sections (registration): the job that runs VALIS in its own process and environment
(align_worker.py, run with DIVA's own Python), and the alignments kept in DIVA's database.

An alignment is a reference slide and the slides aligned to it. What is kept is DIVA's own: for each slide, where a
grid of its points lands on the reference and the other way (level-0 px), so points map between them without VALIS;
the accuracy check (tissue patches, error in µm); an overlay picture of each slide on the reference; and VALIS's
warp of each slide (its matrix and displacement field), so the aligned images can be written later without VALIS
(Export aligned images…, align_export.py). VALIS's own files are temporary.

Tables (in the AnnotationStore's file, written by its writer thread):
- alignments: id, reference (slide key), slides (JSON: [{key, name, path, image}], the reference first), status ("running",
  "done", "failed", "cancelled"), message, started, ended, settings (JSON), report (JSON), deleted_version.
- alignment_data: id, data (the worker's .npz)."""
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, Signal

from . import annotations as anno, sessionlog

_SCHEMA = """
CREATE TABLE IF NOT EXISTS alignments (
    id INTEGER PRIMARY KEY, reference TEXT, slides TEXT, status TEXT, message TEXT, started REAL, ended REAL,
    settings TEXT, report TEXT, deleted_version INTEGER);
CREATE TABLE IF NOT EXISTS alignment_data (id INTEGER PRIMARY KEY, data BLOB);
"""
# what VALIS reads here: scanner files DIVA opens (OpenSlide's formats), DICOM folders, and (O)TIFF
FORMATS = (".svs", ".ndpi", ".mrxs", ".scn", ".tif", ".tiff", ".vms", ".vmu", ".svslide", ".bif")
# the two networks VALIS matches slides with (DISK, LightGlue), as PyTorch keeps them: they come with the installed
# DIVA; run from its source, VALIS downloads them the first time
WEIGHTS = Path(__file__).parent / "assets" / "models" / "torch"


def valis_python():
    """The Python that runs the VALIS worker: DIVA's own, when VALIS is installed in it (the alignment packages,
    see requirements-align.txt and tools/valis/README.md); else None."""
    if importlib.util.find_spec("valis") is None:
        return None
    return sys.executable


def slide_key(slide):
    return getattr(slide, "anno_key", None) or anno.AnnotationStore.slide_key(slide.path)


def image_name(slide):
    """The aligned image's file name: the slide's name without its extension, then its slide ID (two slides can
    share a name, e.g. CMU-1.svs and CMU-1.ndpi). A slide outside the library has no ID: its format then."""
    name = Path(slide.name).name
    low = name.casefold()
    ext = next((e for e in (".ome.tiff", ".ome.tif") if low.endswith(e)), Path(name).suffix)
    stem = name[:len(name) - len(ext)] if ext else name
    tag = f"slide{slide.lib_id}" if getattr(slide, "lib_id", None) is not None else ext.lstrip(".").replace(".", "-")
    return f"{stem}_{tag}_aligned.ome.tiff" if tag else f"{stem}_aligned.ome.tiff"


def image_names(slides):
    """image_name for each slide, made unique within the set (a number added where two still match)."""
    out, seen = [], set()
    for s in slides:
        n, k = image_name(s), 2
        base = n[:-len("_aligned.ome.tiff")]
        while n.casefold() in seen:
            n, k = f"{base}-{k}_aligned.ome.tiff", k + 1
        seen.add(n.casefold())
        out.append(n)
    return out


def problem(slides):
    """Why these slides can't be aligned (one line), or None."""
    if len(slides) < 2:
        return "Select two slides or more"
    paths = [str(Path(s.path).resolve()).casefold() for s in slides]
    if len(set(paths)) < len(paths):
        return "The same slide file is selected twice"
    for s in slides:
        p = Path(s.path)
        if p.is_dir():
            if not any(p.glob("*.dcm")):
                return f"{s.name}: this format can't be aligned yet"
        elif not str(p).casefold().endswith(FORMATS):
            return f"{s.name}: this format can't be aligned yet"
        if not p.exists():
            return f"{s.name}: file not found"
    if valis_python() is None:
        return "Aligning needs the alignment packages (see requirements-align.txt)"
    return None


# ---------------------------------------------------------------- how long it takes
STEPS = ["Reading slides", "Finding tissue", "Matching features", "Fine alignment", "Checking accuracy"]
# seconds per unit on the development laptop (CMU-1 .svs + .ndpi), until this computer has its own
DEFAULT_RATES = {"Reading slides": 1.0, "Finding tissue": 9.0, "Matching features": 6.0, "Fine alignment": 36.0,
                 "Checking accuracy": 11.0, "Saving": 2.0}
EXPORT_RATE = 0.07               # seconds per megapixel exported (Export aligned images…; CMU-1 .svs + .ndpi), until measured here


def _units(step, n, mpx):
    """What a step's time grows with: slides, pairs compared, pairs checked."""
    return {"Matching features": n * (n - 1) / 2, "Checking accuracy": n - 1, "Saving": 1}.get(step, n)


def megapixels(slide):
    """The slide's full-resolution size in megapixels (its scanned area), or None if it can't be read."""
    w, h = getattr(slide, "width", 1), getattr(slide, "height", 1)
    b = getattr(slide, "bounds", None)
    if b:
        w, h = b[2], b[3]
    if w * h <= 1:
        try:
            import openslide
            with openslide.OpenSlide(str(slide.path)) as o:
                p = o.properties
                w = int(p.get(openslide.PROPERTY_NAME_BOUNDS_WIDTH, o.dimensions[0]))
                h = int(p.get(openslide.PROPERTY_NAME_BOUNDS_HEIGHT, o.dimensions[1]))
        except Exception:
            return None
    return w * h / 1e6


def step_names():
    return STEPS + ["Saving"]


def estimate(history, mpx):
    """Seconds each step should take (step_names order) for slides of `mpx` megapixels: from this computer's last
    alignments (`history`: their reports), else DEFAULT_RATES."""
    n = len(mpx)
    mpx = [m or 0.0 for m in mpx]
    rates = {}
    for r in history[:8]:
        k, done = r.get("n"), r.get("seconds") or {}
        if not k:
            continue
        for st, s in done.items():
            u = _units(st, k, r.get("mpx") or [0])
            if u > 0:
                rates.setdefault(st, []).append(s / u)
    return [_units(st, n, mpx) * (float(np.median(rates[st])) if st in rates else DEFAULT_RATES[st])
            for st in step_names()]


def export_estimate(history, mpx):
    """Seconds to export images of `mpx` megapixels each: from this computer's last exports (`history`: the
    alignments' reports, newest first), else EXPORT_RATE."""
    rates = [e["seconds"] / e["mpx"] for r in history for e in (r.get("exports") or []) if e.get("mpx")][-8:]
    rate = float(np.median(rates)) if rates else EXPORT_RATE
    return [rate * (m or 0.0) for m in mpx]


# ---------------------------------------------------------------- the alignments in the database
class AlignStore:
    """The alignments, kept in memory as well. `listeners`: f() after any change. One left "running" by a DIVA
    that didn't close normally is marked failed."""

    def __init__(self, store):
        self.store = store
        db = store.db
        db.executescript(_SCHEMA)
        db.execute("UPDATE alignments SET status='failed', message='DIVA closed while it ran', ended=started "
                   "WHERE status='running'")
        rows = db.execute("SELECT id, reference, slides, status, message, started, ended, settings, report "
                          "FROM alignments WHERE deleted_version IS NULL ORDER BY id").fetchall()
        self._all = {}
        for i, ref, sl, st, msg, t0, t1, sett, rep in rows:
            self._all[i] = {"id": i, "reference": ref, "slides": json.loads(sl or "[]"), "status": st,
                            "message": msg or "", "started": t0, "ended": t1, "settings": json.loads(sett or "{}"),
                            "report": json.loads(rep) if rep else None}
        self._next = (db.execute("SELECT max(id) FROM alignments").fetchone()[0] or 0) + 1
        self._data = {}
        self.listeners = []
        self.hidden = lambda: set()          # keys of slides in the Trash: their alignments aren't offered

    def forget(self, keys):
        """Slides deleted for good: the alignments they were in are gone from the database; drop them here too."""
        gone = [i for i, a in self._all.items() if any(s["key"] in keys for s in a["slides"])]
        for i in gone:
            del self._all[i]
            self._data.pop(i, None)
        if gone:
            self._changed()

    def _changed(self):
        for f in list(self.listeners):
            f()

    def start(self, slides, settings):
        """A new alignment, "running": `slides` [{key, name, path}], the reference first."""
        aid, self._next = self._next, self._next + 1
        a = {"id": aid, "reference": slides[0]["key"], "slides": list(slides), "status": "running", "message": "",
             "started": time.time(), "ended": None, "settings": dict(settings), "report": None}
        self._all[aid] = a
        self.store.submit([("INSERT INTO alignments (id, reference, slides, status, message, started, settings) "
                            "VALUES (?,?,?,?,?,?,?)", (aid, a["reference"], json.dumps(a["slides"]), "running", "",
                                                       a["started"], json.dumps(a["settings"])))], versioned=False)
        self._changed()
        return a

    def finish(self, aid, report, data):
        a = self._all[aid]
        a.update(status="done", ended=time.time(), report=report)
        self._data[aid] = data
        self.store.submit([("UPDATE alignments SET status='done', ended=?, report=? WHERE id=?",
                            (a["ended"], json.dumps(report), aid)),
                           ("INSERT OR REPLACE INTO alignment_data (id, data) VALUES (?,?)", (aid, data))],
                          versioned=False)
        self._changed()

    def fail(self, aid, message, cancelled=False):
        a = self._all.get(aid)
        if a is None:
            return
        st = "cancelled" if cancelled else "failed"
        a.update(status=st, ended=time.time(), message=message or "")
        self.store.submit([("UPDATE alignments SET status=?, ended=?, message=? WHERE id=?",
                            (st, a["ended"], a["message"], aid))], versioned=False)
        self._changed()

    def note_export(self, aid, folder, mpx, seconds):
        """An export of this alignment's images finished (kept in its report, for export_estimate)."""
        a = self._all.get(aid)
        if a is None or not a["report"]:
            return
        ex = a["report"].setdefault("exports", [])
        ex.append({"folder": str(folder), "mpx": round(float(mpx), 1), "seconds": round(float(seconds), 1),
                   "when": time.time()})
        del ex[:-8]
        self.store.submit([("UPDATE alignments SET report=? WHERE id=?", (json.dumps(a["report"]), aid))],
                          versioned=False)
        self._changed()

    def get(self, aid):
        return self._all.get(aid)

    def history(self):
        """The finished alignments' reports, newest first (for estimate)."""
        return [a["report"] for a in sorted(self._all.values(), key=lambda a: -a["id"])
                if a["status"] == "done" and a["report"]]

    def for_slide(self, key):
        """The finished alignments a slide is in, newest first (not ones with a slide in the Trash)."""
        hidden = self.hidden()
        return [a for a in sorted(self._all.values(), key=lambda a: -a["id"])
                if a["status"] == "done" and any(s["key"] == key for s in a["slides"])
                and not any(s["key"] in hidden for s in a["slides"])]

    def data(self, aid):
        """The worker's arrays (dict), or None."""
        if aid not in self._data:
            self.store.flush()
            with self.store.snapshot():
                row = self.store.db.execute("SELECT data FROM alignment_data WHERE id=?", (aid,)).fetchone()
            if row is None:
                return None
            self._data[aid] = row[0]
        z = np.load(io.BytesIO(self._data[aid]))
        return {k: z[k] for k in z.files}


def map_points(data, i, xy, to_reference=True):
    """Points (n, 2) of slide i (1, 2, ... after the reference) on the reference, or the reference's on slide i
    (`to_reference` False). Level-0 px. Bilinear between the grid points; points off the slide take its edge's."""
    from scipy.interpolate import RegularGridInterpolator
    pts, xs, ys = ((data[f"g{i}_to_ref"], data[f"g{i}_xs"], data[f"g{i}_ys"]) if to_reference else
                   (data[f"ref_to_g{i}"], data[f"ref_xs{i}"], data[f"ref_ys{i}"]))
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    q = np.column_stack([np.clip(xy[:, 1], ys[0], ys[-1]), np.clip(xy[:, 0], xs[0], xs[-1])])
    return np.column_stack([RegularGridInterpolator((ys, xs), pts[..., c])(q) for c in (0, 1)])


class PointMap:
    """Points and shapes between any two of an alignment's slides (level-0 px), through the reference. Slides are
    numbered as in the alignment: 0 the reference, 1, 2, ... the others. Bilinear between the grid points and
    straight on beyond them (unlike map_points, which holds points off the grid at its edge), so shapes near a
    slide's edge keep their form. Each slide's interpolators are built once."""

    def __init__(self, data):
        self.data = data
        self._f = {}

    def _interp(self, i, to_ref):
        f = self._f.get((i, to_ref))
        if f is None:
            from scipy.interpolate import RegularGridInterpolator
            d = self.data
            pts, xs, ys = ((d[f"g{i}_to_ref"], d[f"g{i}_xs"], d[f"g{i}_ys"]) if to_ref else
                           (d[f"ref_to_g{i}"], d[f"ref_xs{i}"], d[f"ref_ys{i}"]))
            f = [RegularGridInterpolator((np.asarray(ys, float), np.asarray(xs, float)), np.asarray(pts[..., c], float),
                                         bounds_error=False, fill_value=None) for c in (0, 1)]
            self._f[(i, to_ref)] = f
        return f

    def map(self, i, j, xy):
        """Points (n, 2) of slide i on slide j."""
        xy = np.asarray(xy, np.float64).reshape(-1, 2)
        if i == j:
            return xy.copy()
        for k, to_ref in ((i, True), (j, False)):
            if k != 0:
                f = self._interp(k, to_ref)
                q = xy[:, ::-1]
                xy = np.column_stack([f[0](q), f[1](q)])
        return xy

    def step(self, i):
        """The spacing of slide i's grid (level-0 px of slide i)."""
        d = self.data
        xs = d["ref_xs1"] if i == 0 else d[f"g{i}_xs"]
        return float(np.median(np.diff(np.asarray(xs, float)))) if len(xs) > 1 else 64.0

    def map_shape(self, i, j, g):
        """A shape (shapely polygon(s)) of slide i on slide j: its edges first cut into pieces no longer than half
        the grid's spacing, so they bend with the tissue between the grid points; repaired if the warp folded it."""
        import shapely
        if g is None or g.is_empty or i == j:
            return g
        g = shapely.segmentize(g, max(1.0, self.step(i) / 2))
        g = shapely.transform(g, lambda c: self.map(i, j, c))
        if not g.is_valid:
            g = shapely.make_valid(g)
        return anno.polygonal(g)


def index_of(a, slide):
    """A slide's number in alignment `a` (0: the reference), or None."""
    key = slide_key(slide)
    return next((k for k, s in enumerate(a["slides"]) if s["key"] == key), None)


def report_from(data, slides, seconds_total):
    """The report (JSON-able) from the worker's arrays: per slide after the reference, the accuracy check."""
    info = json.loads(str(data["report"]))
    pairs = []
    for i, s in enumerate(slides[1:], 1):
        e = data[f"err{i}"][:, 2] if f"err{i}" in data else np.zeros(0)
        med = float(np.median(e)) if len(e) else None
        p90 = float(np.percentile(e, 90)) if len(e) else None
        pairs.append({"index": i, "key": s["key"], "name": s["name"], "median": med, "p90": p90, "n": int(len(e))})
    return {"pairs": pairs, "seconds": info.get("seconds", {}), "total": round(seconds_total, 1),
            "valis": info.get("valis"), "mpp": info.get("mpp")}


# ---------------------------------------------------------------- the job
class AlignJob(QObject):
    """Align slides in VALIS's process. Signals arrive on the interface thread (queued from the reader thread):
    steps(list of names), step(index, text), done(report dict, data bytes), failed(message, canceled)."""
    steps = Signal(list)
    step = Signal(int, str)
    done = Signal(dict, bytes)
    failed = Signal(str, bool)

    def __init__(self, slides, reference, parent=None):
        """`slides`: the slides (DIVA's), `reference` one of them."""
        super().__init__(parent)
        order = [reference] + [s for s in slides if s is not reference]
        self.slides = [{"key": slide_key(s), "name": s.name, "path": str(s.path), "image": n}
                       for s, n in zip(order, image_names(order))]
        self.mpx = [megapixels(s) for s in order]
        self.tmp = Path(tempfile.mkdtemp(prefix="diva_align_"))
        self.proc = None
        self.cancelled = False
        self.err = []
        self.t0 = None

    def start(self):
        job = {"slides": [s["path"] for s in self.slides], "reference": self.slides[0]["path"],
               "work": str(self.tmp / "work")}
        (self.tmp / "job.json").write_text(json.dumps(job), encoding="utf-8")
        flags = 0x08000000 if os.name == "nt" else 0          # no console window
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        env.pop("PYTHONPATH", None)
        if WEIGHTS.exists():
            env["TORCH_HOME"] = str(WEIGHTS)
        self.t0 = time.time()
        # its own process (a crash or a memory spike can't take DIVA down), started from DIVA's folder so VALIS's
        # readers can import DIVA's (workbench.slides)
        self.proc = subprocess.Popen([valis_python(), "-m", "workbench.align_worker", str(self.tmp / "job.json")],
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",
                                     errors="replace", creationflags=flags, env=env,
                                     cwd=str(Path(__file__).resolve().parents[1]))
        threading.Thread(target=self._read_err, name="align-stderr", daemon=True).start()
        threading.Thread(target=self._read, name="align-lines", daemon=True).start()
        sessionlog.log("job", f"aligning {len(self.slides)} slides to {self.slides[0]['name']}")

    def _read_err(self):
        for line in self.proc.stderr:
            self.err.append(line)
            del self.err[:-200]

    def _read(self):
        result, error = None, None
        for line in self.proc.stdout:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if "steps" in d:
                self.steps.emit(list(d["steps"]))
            elif "step" in d:
                self.step.emit(int(d["step"]), f"{d['part']}/{d['of']}" if "part" in d else "")
            elif d.get("done"):
                result = d["result"]
            elif "error" in d:
                error = d["error"]
        self.proc.wait()
        if self.cancelled:
            self._clean()
            self.failed.emit("Canceled", True)
            return
        if result is None or self.proc.returncode != 0:
            tail = "".join(self.err[-8:]).strip()
            msg = error or (tail.splitlines()[-1] if tail else f"stopped (code {self.proc.returncode})")
            sessionlog.log("job", f"aligning failed: {msg}\n{tail}")
            self._clean()
            self.failed.emit(msg, False)
            return
        try:
            raw = Path(result).read_bytes()
            data = np.load(io.BytesIO(raw))
            report = report_from({k: data[k] for k in data.files}, self.slides, time.time() - self.t0)
            report.update(n=len(self.slides), mpx=[m or 0.0 for m in self.mpx])
        except Exception as e:
            sessionlog.failure("reading the alignment's result", e)
            self._clean()
            self.failed.emit(f"couldn't read the result: {e}", False)
            return
        self._clean()
        self.done.emit(report, raw)

    def cancel(self):
        """Stop now: VALIS's process and any it started; nothing is kept."""
        self.cancelled = True
        if self.proc is not None and self.proc.poll() is None:
            if os.name == "nt":
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(self.proc.pid)], capture_output=True,
                               creationflags=0x08000000)
            else:
                self.proc.kill()

    def running(self):
        return self.proc is not None and self.proc.poll() is None

    def _clean(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

