"""What the Review tab asks of the main window: the open slide's analysis runs, which one is
shown, and turning results into editable labels."""

import queue
import threading
import time

import numpy as np
from PySide6.QtCore import QObject, Qt, Signal, Slot

from . import annotations as anno, pickers, runs, sessionlog, tissue_model


class ShapeWorker(QObject):
    """Shape numbers for runs made without them, worked out one run at a time on a background thread;
    `ready(job, columns)` is called on the interface thread (columns None: it couldn't)."""
    done = Signal(object, object)

    def __init__(self, ready, parent=None):
        super().__init__(parent)
        self.ready = ready
        self.jobs = queue.Queue()
        self.thread = None
        self.done.connect(self._deliver, Qt.QueuedConnection)

    def add(self, job):
        if self.thread is None:
            self.thread = threading.Thread(target=self._work, name="diva-shapes", daemon=True)
            self.thread.start()
        self.jobs.put(job)

    def _work(self):
        while True:
            job = self.jobs.get()
            try:
                cols = runs.shape_columns(job["cells"], job["objs"], job["px"], job["mpp"])
            except Exception as e:
                cols = None
                sessionlog.log("error", f"shape numbers of run {job['run']}: {e}")
            try:
                self.done.emit(job, cols)
            except RuntimeError:                       # DIVA is closing
                return

    @Slot(object, object)
    def _deliver(self, job, cols):
        self.ready(job, cols)


class ReviewHost:
    """What the Review tab asks of the main window (see review_tab.ReviewTab): the open slide's runs, which one is
    shown, its objects on the slide and in the table (both ways), CSV export, and making layers or cells from it.
    The dialogs (choose_folder, choose_classes, confirm) are methods so tests can replace them."""
    OUTLINE_MOST = 300                 # selected objects outlined on the slide at most

    def __init__(self, win):
        self.w = win
        self._lab_cache = {}            # one class's labeled mask (runs.class_labels)
        self.stale = False              # the open slide changed while the tab was out of sight: fill it when shown
        self._shapes = ShapeWorker(self._shapes_ready, win)
        self._asked = {}                # id(a run's objects) -> the objects, queued for shape numbers

    @property
    def tab(self):
        return self.w.tools.results

    def objects_of(self, r, wait=False):
        """A run's objects. An area run without its shape numbers (perimeter, circularity, ...: made before they
        existed, or clusters) gets them from its class map, once, and they are saved: in the background, the objects
        given back without them meanwhile, or with `wait` here and now (an export)."""
        w = self.w
        objs = w.run_store.objects(r["id"])
        if objs is not None and r["kind"] in runs.AREA_KINDS and "perim" not in objs:
            ov = w.run_overlay(r)
            if ov is not None and ov.get("labels") is not None and len(objs["cls"]):
                job = {"run": r["id"], "cells": ov["labels"], "objs": objs, "px": float(ov["px"]),
                       "mpp": ((r.get("record") or {}).get("slide") or {}).get("mpp")}
                if wait:
                    self._shapes_ready(job, runs.shape_columns(job["cells"], objs, job["px"], job["mpp"]))
                elif id(objs) not in self._asked:
                    self._asked[id(objs)] = objs
                    self._shapes.add(job)
        return objs

    def _shapes_ready(self, job, cols):
        w, objs, rid = self.w, job["objs"], job["run"]
        if cols is None or "perim" in objs:           # (failed: not asked again; or an export got there first)
            return
        self._asked.pop(id(objs), None)
        if w.run_store.get(rid) is None or w.run_store.objects(rid) is not objs:
            return                                    # deleted, or its clusters merged meanwhile
        objs.update(cols)
        w.run_store.save_objects(rid, objs)
        self.tab.shapes_ready(objs)

    # ---- the list
    def refresh(self):
        w = self.w
        s = getattr(w, "active", None)
        if w.run_store is None or not hasattr(w.tools, "results"):
            return
        self.stale = w.tools.tabs.currentWidget() is not self.tab
        if self.stale:
            pass                                      # out of sight: filled when the tab is opened (app._tab_changed)
        elif s is None:
            self.tab.set_runs(None, [], None, None)
        else:
            r = w.shown_run(s)
            objs = self.objects_of(r) if r is not None and r["kind"] not in runs.PICTURE_KINDS else None
            self.tab.set_runs(s, w.run_store.for_slide(w._cell_key(s)), r, objs)
        self._lab_cache.clear()
        w.viewer.set_object_outline([])
        if w.runs_window is not None and w.runs_window.isVisible():
            w.runs_window.refresh()

    def runs_changed(self):
        w = self.w
        if w.runs_window is not None and w.runs_window.isVisible():
            w.runs_window.refresh()

    def select_run(self, rid):
        w = self.w
        s = w.active
        if s is None:
            return
        sessionlog.log("click", f"Review tab: run {rid}")
        run = w.run_store.get(rid)
        if run and run["kind"] == "phenotype":
            w.overlay_buttons["detections"].setChecked(False)
        w.show_run(s, rid)

    def delete_run(self, rid):
        w = self.w
        r = w.run_store.get(rid)
        if r is None or not self.confirm("Delete run", f"Delete run {rid} ({r['title']}) and its overlay?\n\n"
                                         "Ctrl+Z undoes it.", "Delete"):
            return
        self._delete_run(rid)
        w.history.push(f"delete run {rid}", lambda: self._restore_run(r), lambda: self._delete_run(rid))
        w.notify(f"Deleted run {rid} (Ctrl+Z to undo)", 2500)

    def _delete_run(self, rid):
        w = self.w
        w.run_store.delete(rid)
        w._overlays.pop(rid, None)
        if w.active is not None:
            w._show_result(w.active)

    def _restore_run(self, r):
        w = self.w
        w.run_store.restore(r)
        w._overlays.pop(r["id"], None)
        if w.active is not None:
            w._show_result(w.active)

    def log_rows(self):
        """Analysis > Analysis runs: every run of a slide still in the library."""
        w = self.w
        names = {w._cell_key(s): s.name for s in w._library_slides()}
        out = []
        for r in w.run_store.all() if w.run_store is not None else []:
            if r["slide"] not in names:
                continue
            secs = (r["ended"] - r["started"]) if r.get("ended") else (time.time() - r["started"])
            out.append((r["id"], names[r["slide"]], runs.KINDS.get(r["kind"], r["kind"]), r["title"],
                        time.strftime("%Y-%m-%d %H:%M", time.localtime(r["started"])), f"{secs:.0f} s",
                        runs.STATUS.get(r["status"], r["status"]), r.get("message") or ""))
        return out

    # ---- objects: the table and the slide
    def _shown(self):
        """(run, its objects, its overlay) shown on the open slide, or None."""
        w = self.w
        s = w.active
        r = w.shown_run(s) if s is not None else None
        if r is None or r["kind"] in runs.PICTURE_KINDS:
            return None
        objs = self.objects_of(r)
        ov = w.run_overlay(r)
        if objs is None or ov is None:
            return None
        return r, objs, ov

    def pick_at(self, x, y, tol, mode):
        """A Select-tool click on the slide that hit no shape or cell: with the Review tab open and a run shown,
        the object there is selected in the table. True when one was."""
        w = self.w
        if w.tools.tabs.currentWidget() is not self.tab or not w.viewer.result_shown:
            return False
        got = self._shown()
        if got is None:
            return False
        r, objs, ov = got
        if r["kind"] in runs.POINT_KINDS:
            if not len(objs["cx"]):
                return False
            d2 = (objs["cx"] - x) ** 2 + (objs["cy"] - y) ** 2
            i = int(np.argmin(d2))
            reach = max(tol, w.viewer.cell_pick_radius())
            if d2[i] > reach * reach:
                return False
        else:
            if ov.get("labels") is None:
                return False
            x0, y0 = ov.get("origin", (0, 0))
            i = runs.object_at(ov["labels"], objs, ov["px"], x - x0, y - y0, self._lab_cache)
            if i is None:
                return False
        sessionlog.log("select", f"run {r['id']}: object {i + 1} at ({x:,.0f}, {y:,.0f})")
        self.tab.select_objects([i], mode)
        return True

    def _outline(self, r, objs, ov, i):
        if r["kind"] in runs.POINT_KINDS:
            mpp = getattr(self.w.active, "mpp", None) or 0.5
            return anno.shapely.Point(float(objs["cx"][i]), float(objs["cy"][i])).buffer(6.0 / mpp)
        mask, (bx, by) = runs.object_mask(ov["labels"], objs, i, self._lab_cache)
        g = tissue_model.mask_geometry(mask, ov["px"])
        from shapely import affinity
        x0, y0 = ov.get("origin", (0, 0))
        return affinity.translate(g, x0 + bx * ov["px"], y0 + by * ov["px"])

    def objects_selected(self, idx):
        w = self.w
        got = self._shown()
        if got is None or not idx:
            w.viewer.set_object_outline([])
            return
        r, objs, ov = got
        if r["kind"] not in runs.POINT_KINDS and ov.get("labels") is None:
            return
        w.viewer.set_object_outline([self._outline(r, objs, ov, i) for i in idx[:self.OUTLINE_MOST]])
        if len(idx) == 1:
            i = idx[0]
            k = int(objs["cls"][i])
            names = [c["name"] for c in (r.get("summary") or {}).get("classes", [])]
            nm = names[k] if k < len(names) else str(k)
            extra = (f", {float(objs['area'][i]):,.1f} {(r['summary'] or {}).get('unit', 'µm²')}"
                     if r["kind"] in runs.AREA_KINDS else f", score {float(objs['score'][i]):.2f}")
            w.notify(f"Run {r['id']}: object {i + 1}, {nm}{extra}", 2500)

    def zoom_to_object(self, i):
        got = self._shown()
        if got is None:
            return
        r, objs, ov = got
        g = self._outline(r, objs, ov, i)
        if g is not None and not g.is_empty:
            self.w._zoom_to_shape(g)

    # ---- export and making labels
    def choose_folder(self):
        from . import dialogs
        return dialogs.pick_folder(self.w, "Export CSV to", "csv")

    def choose_classes(self, classes):
        """Which classes to make layers of ([class numbers]), or None (canceled)."""
        dlg = pickers.ClassPicker(self.w, classes)
        return dlg.picked() if dlg.exec() else None

    def confirm(self, title, text, go):
        from . import chrome
        return chrome.ask(self.w, title, text, go)

    def export_csv(self, r):
        w = self.w
        if r is None or w.active is None:
            return
        folder = self.choose_folder()
        if not folder:
            return
        try:
            paths = runs.export_csv(r, self.objects_of(r, wait=True), folder, w.active.name)
        except OSError as e:
            self.tab.say(f"Couldn't export: {e}")
            return
        self.tab.say(f"Exported {len(paths)} CSV file{'s' if len(paths) != 1 else ''}", "\n".join(str(p) for p in paths))
        from . import exports
        exports.record("Run CSV", f"run {r['id']} ({r.get('title') or r['kind']})", paths, [w.active.name])

    def convert(self, r):
        if r is None or self.w.active is None:
            return
        if r["kind"] in ("nuclei", "phenotype"):
            return self.make_cells(r)
        if r["kind"] in runs.AREA_KINDS:
            return self.make_layers(r)

    def make_layers(self, r, picked=None):
        """Ticked classes of an area run, each its own new layer ("Tumor (run 12)"), as one undo step."""
        w = self.w
        s = w.active
        ov = w.run_overlay(r)
        classes = (r.get("summary") or {}).get("classes") or []
        if ov is None or ov.get("labels") is None or not classes:
            return
        if picked is None:
            picked = self.choose_classes(classes)
        if not picked:
            return
        cells, px = ov["labels"], ov["px"]
        mpp = s.mpp or 0.5
        doc = w.annotation_doc(s)
        from shapely import affinity
        x0, y0 = ov.get("origin", (0, 0))
        made = []
        for k in picked:
            geom = tissue_model.mask_geometry(cells == k, px, min_area_px2=0.002 * 1e6 / mpp ** 2)
            if geom.is_empty:
                continue
            if x0 or y0:
                geom = affinity.translate(geom, x0, y0)
            if not made:
                doc.record(f"make layers from run {r['id']}", [])
            lay = anno.Layer(f"{classes[k]['name']} (run {r['id']})", classes[k]["color"])
            for g in getattr(geom, "geoms", [geom]):
                lay.annos.append(anno.Annotation(g, "polygon"))
            doc.layers.append(lay)
            made.append(lay)
        if not made:
            self.tab.say("Nothing to make: those classes have no pieces big enough")
            return
        doc.active = len(doc.layers) - 1
        for lay in made:
            doc.changed(lay)
        w._show_doc(doc)
        n = sum(len(l.annos) for l in made)
        self.tab.say(f"Made {len(made)} layer{'s' if len(made) != 1 else ''} ({n:,} shapes)",
                     ", ".join(l.name for l in made) + ". In the Label tab; Ctrl+Z undoes it")

    def make_cells(self, r):
        """Add a saved run's missing points to Label (a phenotype run: with its predicted classes)."""
        w = self.w
        if r["kind"] == "phenotype":
            try:
                added = w.add_phenotype_cells(r)
            except ValueError as e:
                self.tab.say(str(e))
                return
            if w.viewer.cells:
                w.overlay_buttons["detections"].setChecked(True)
            if added:
                self.tab.say(f"Added {added:,} classed dots", "A new class in Label > Cells. Ctrl+Z to undo")
            else:
                self.tab.say("This run's dots are already there")
            return
        count = w.add_nuclei_cells(r)
        if w.viewer.cells:
            w.overlay_buttons["detections"].setChecked(True)
        if count:
            self.tab.say(f"Added {count:,} dots", "A new class in Label > Cells. Ctrl+Z to undo")
        else:
            self.tab.say("This run's dots are already there")
