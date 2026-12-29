"""What the Explore tab's clusters, similar tissue and MIL classification ask of the main window: their queued jobs
(on the embeddings, see embed_tools.py), their results as analysis runs, the cluster list's edits, the similar-
tissue heat map (temporary until kept), slide labels and MIL models."""
import csv
import threading
import time

import numpy as np
from PySide6.QtCore import QEvent, QObject, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap, QIcon
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QComboBox, QGridLayout, QHBoxLayout,
                               QHeaderView, QToolButton, QTreeWidget, QTreeWidgetItem, QVBoxLayout)

from . import annotations as anno, chrome, embed_tools as ET, features, runs, sessionlog, tissue_model
from .slide_labels import PATIENT
from .widgets import button, data_table, label


def _plural(n, word):
    return f"{n:,} {word}{'s' if n != 1 else ''}"


class _PickFilter(QObject):
    """Pick example: a click on the slide (Shift: add to it) is the example; Esc stops."""

    def __init__(self, host):
        super().__init__()
        self.host = host

    def eventFilter(self, obj, e):
        t = e.type()
        if t == QEvent.MouseButtonPress and e.button() == Qt.LeftButton and e.buttons() == Qt.LeftButton:
            v = self.host.w.viewer
            p = v.mapToScene(e.position().toPoint())
            self.host.example_at(p.x(), p.y(), bool(e.modifiers() & Qt.ShiftModifier))
            return True
        if t in (QEvent.MouseButtonRelease, QEvent.MouseButtonDblClick) and e.button() == Qt.LeftButton:
            return True
        if t == QEvent.KeyPress and e.key() == Qt.Key_Escape:
            self.host.tab.sim_pick.setChecked(False)
            return True
        return False


class _Ready(QObject):
    """A similar-tissue heat map worked out on its own thread, handed to the interface thread."""
    done = Signal(object)


class ExploreHost:
    def __init__(self, w):
        self.w = w
        self.tab = w.tools.explore
        self.tab.host = self
        self._ready = _Ready()
        self._ready.done.connect(self._sim_ready)
        self._seq = 0                  # the newest example asked for (an older one finishing is dropped)
        self._slider = QTimer(self.tab, singleShot=True, interval=30, timeout=lambda: self._heat())
        self._cl = {}                  # clustering id -> clustering (cached)
        self._hidden = {}              # clustering id -> shown clusters hidden on the slide (this session)
        self._list_cid = None          # the clustering in the cluster list
        self._sim = None               # the heat map shown: slide, tok, idx, q, sim, lo, hi, text, layers
        self._example = None           # the example itself: its slide, patches, vector, text, µm/px
        self._temp = None              # (slide, overlay): the heat map until kept
        self._hits = []                # search results: (slide, score, (x, y), picture)
        self._results = None           # the last search: (example text, seconds)
        self._results_dlg = None
        self._filter = None
        if w.embed_store is not None:
            self.tab.set_clusterings(w.embed_store.items("clusters"))
            self.tab.set_models(self._models())
        else:
            self.tab.set_models([])
        if w.slide_labels is not None:
            w.slide_labels.listeners.append(self.refresh_fields)
        self.refresh_fields()
        self.model_changed()
        self.refresh_lists()

    # ---------------------------------------------------------------- shared
    def _key(self, s):
        return self.w._cell_key(s)

    def _mpp(self, slide, scale=None):
        return max(features.SCALES.get(scale or self.tab.scale(), features.FEAT_MPP), slide.mpp or 0.5)

    def _tok(self, slide, mpp=None):
        return features.load_embeddings(self._key(slide), mpp if mpp is not None else self._mpp(slide))

    def _say(self, text):
        self.tab.set_status(text)

    def _done_run(self, slide, kind, title, rec, img, px, summary=None, objs=None, labels=None, params=None,
                  shown_labels=None, secs=None, device=None):
        """A finished analysis run with its picture (and class map)."""
        w = self.w
        key = self._key(slide)
        r = w.run_store.start(key, kind, title, rec) if w.run_store is not None else None
        mid = (w.feature_store.add_map(key, None, img, px, params or {"name": title}, labels=labels)
               if w.feature_store is not None else None)
        if r is None:
            return None
        rid = r["id"]
        w.run_store.finish(rid, summary, objs, mid, record={"secs": secs, "device": device, "map_px": px})
        w._overlays[rid] = {"image": img, "px": px, "name": title, "profile_id": None, "params": params or {},
                            "labels": shown_labels, "run": rid}
        w._shown_run[id(slide)] = rid
        return rid

    def _show_after(self, slides):
        w = self.w
        if slides and w.active not in slides:
            w.open_slide(slides[0])
        w.overlay_buttons["tissue"].setChecked(True)
        w._show_result(w.active)

    def refresh_lists(self):
        """The open slide changed: the cluster list, the example's state."""
        self.refresh_clusters()
        self._example_state()

    # ---------------------------------------------------------------- clusters
    def _clustering(self, cid):
        if cid is None or self.w.embed_store is None:
            return None
        if cid not in self._cl:
            self._cl[cid] = self.w.embed_store.get(cid)
        return self._cl[cid]

    def _cluster_run(self, slide=None):
        """The clusters run shown on the slide (the open one), or None."""
        s = slide if slide is not None else getattr(self.w, "active", None)
        r = self.w.shown_run(s) if s is not None else None
        return r if r is not None and r["kind"] == "clusters" else None

    @staticmethod
    def _cid(r):
        return ((r or {}).get("record") or {}).get("clustering", {}).get("id")

    def refresh_clusters(self):
        r = self._cluster_run()
        cid = self._cid(r) if r is not None else None
        prof, shares, note = None, None, ""
        if cid is not None:
            prof = self._clustering(cid)
            ov = self.w.run_overlay(r)
            if prof is not None and ov is not None and ov.get("labels") is not None:
                shares = ET.shares(ov["labels"], len(prof["names"]))
        if prof is None:
            cid = self.tab.cl_combo.currentData()
            prof = self._clustering(cid)
            note = ("Run to see the clusters here" if prof is None else
                    "Not on this slide yet: Run puts it on")
        self._list_cid = prof["id"] if prof is not None else None
        self.tab.show_clusters(prof, shares, self._hidden.get(self._list_cid, set()), note)

    def run_clusters(self, slides, cid, k, center, scale, mask=None):
        spec = {"how": "clusters", "cid": cid, "k": int(k), "center": bool(center), "scale": scale}
        mask = self.w.mask_now(mask)
        saved = self._clustering(cid)
        if saved is not None and saved.get("mpp"):         # a saved clustering: at the scale it was made at
            scale = "fine" if float(saved["mpp"]) < 0.9 else "coarse"
        slides = self.w.embed_slides_ok(slides, scale, mask=mask)
        if not slides:
            return

        def analysis(job, toks):
            prof = saved if saved is not None else ET.fit_clusters(toks, k, center)
            out = []
            for i, (s, t) in enumerate(zip(job.slides, toks)):
                if job._cancel.is_set():
                    raise features.Cancelled()
                job.progress.emit(f"Clusters: {s.name}", 0.97 + 0.03 * i / max(1, len(toks)))
                out.append((s, ET.raw_cells(t, ET.assign(prof, t)), t["px"]))
            return {"clustering": prof, "cmaps": out, "new": saved is None}

        n = len(slides)
        sessionlog.log("job", f"Explore clusters asked: {n} slides, {'saved ' + str(cid) if cid else f'k={k}'}")
        self.w.run_embedding_job("clusters", f"Clusters for {_plural(n, 'slide')}", slides, scale, analysis,
                                 self._clusters_done, open_result=lambda j: self.w.open_slide(slides[0]), mask=mask,
                                 spec=spec)

    def _cluster_result(self, prof, raw, px, mpp, hidden=()):
        shown = ET.shown_cells(prof, raw)
        summary, objs = runs.area_stats(shown, px, mpp, ET.classes(prof), shapes=False)
        return summary, objs, ET.cluster_image(prof, shown, hidden), shown

    def _clusters_done(self, result):
        w = self.w
        prof = result["clustering"]
        if result["new"] and w.embed_store is not None:
            prof.update(model=features.MODEL_NAME, mpp=result["mpp"],
                        slides=[s.name for s, _r, _p in result["cmaps"]])
            w.embed_store.add("clusters", prof, time.strftime("Clusters %Y-%m-%d %H:%M"))
        cid = prof.get("id")
        self._cl[cid] = prof
        done = []
        for s, raw, px in result["cmaps"]:
            rec = runs.base_record(s)
            rec.update(backbone=features.MODEL_NAME, mpp=result["mpp"],
                       clustering={"id": cid, "name": prof.get("name"), "k": prof["k"],
                                   "even_out": bool(prof["center_each"])})
            summary, objs, img, shown = self._cluster_result(prof, raw, px, s.mpp, self._hidden.get(cid, ()))
            self._done_run(s, "clusters", prof.get("name", "Clusters"), rec, img, px, summary, objs, labels=raw,
                           params={"name": prof.get("name"), "clustering_id": cid}, shown_labels=shown,
                           secs=result.get("secs"), device=result.get("device"))
            done.append(s)
        if w.embed_store is not None:
            self.tab.set_clusterings(w.embed_store.items("clusters"), select=cid)
        self._say(f"{_plural(len(done), 'slide')} in {result.get('secs', 0):.0f} s, {prof['k']} clusters, "
                  f"{prof.get('name', '')}")
        self._show_after(done)

    def cluster_overlay(self, r, ov):
        """A clusters run's stored map (raw clusters) as its clustering shows it now (merges, colors, hidden)."""
        prof = self._clustering(self._cid(r))
        if prof is None or ov.get("labels") is None:
            return ov
        shown = ET.shown_cells(prof, ov["labels"])
        ov = dict(ov)
        ov["labels"] = shown
        ov["image"] = ET.cluster_image(prof, shown, self._hidden.get(prof["id"], ()))
        return ov

    def _runs_of(self, cid):
        w = self.w
        return [r for r in (w.run_store.all() if w.run_store is not None else [])
                if r["kind"] == "clusters" and r["status"] == "done" and self._cid(r) == cid]

    def _edit_clusters(self, label, new, merged=False):
        """Put the edited clustering in place of the old one, as one undoable step."""
        old, new = dict(self._clustering(new["id"])), dict(new)
        self._restyle(dict(new), merged=merged)
        self.w.history.push(label, lambda: self._restyle(dict(old), merged=merged),
                            lambda: self._restyle(dict(new), merged=merged))

    def _restyle(self, prof, merged=False):
        """The clustering's names / colors / merges changed: saved, and its runs told again."""
        w = self.w
        cid = prof["id"]
        self._cl[cid] = prof
        if w.embed_store is not None:
            w.embed_store.update(prof)
        for r in self._runs_of(cid):
            m = w.feature_store.map_by_id(r["map_id"]) if w.feature_store is not None else None
            if m is None or m.get("labels") is None:
                continue
            mpp = ((r.get("record") or {}).get("slide") or {}).get("mpp")
            shown = ET.shown_cells(prof, m["labels"])
            summary, objs = runs.area_stats(shown, m["px"], mpp, ET.classes(prof), shapes=False)
            w.run_store.restyle(r["id"], summary, objs if merged else None)
            w._overlays.pop(r["id"], None)
        if w.embed_store is not None:
            self.tab.set_clusterings(w.embed_store.items("clusters"))
        if w.active is not None:
            w._show_result(w.active)
        else:
            self.refresh_clusters()

    def cluster_menu(self, k, gpos):
        prof = self._clustering(self._list_cid)
        if prof is None:
            return
        r = self._cluster_run()
        here = r is not None and self._cid(r) == prof["id"]
        others = [(n, (lambda j=j: self.merge(j, k))) for j, n in enumerate(prof["names"]) if j != k]
        entries = [("Rename…", lambda: self.rename(k)), ("Change color…", lambda: self.recolour(k)),
                   ("Merge into", others, bool(others)), None,
                   ("Show examples", lambda: self.examples(k), here),
                   ("Make layer", lambda: self.w.review.make_layers(r, picked=[k]), here)]
        from .widgets import _menu
        _menu(self.tab, entries, self.w.notify).exec(gpos)

    def rename(self, k):
        prof = dict(self._clustering(self._list_cid))
        text, ok = chrome.get_text(self.w, "Rename cluster", "Name", prof["names"][k])
        if ok and text.strip():
            prof["names"] = list(prof["names"])
            prof["names"][k] = text.strip()
            sessionlog.log("edit", f"cluster {k + 1} of clustering {prof['id']} renamed {text.strip()!r}")
            self._edit_clusters("rename cluster", prof)

    def recolour(self, k):
        prof = dict(self._clustering(self._list_cid))
        c = chrome.pick_color(self.w, prof["colors"][k], "Cluster color")
        if c.isValid():
            prof["colors"] = list(prof["colors"])
            prof["colors"][k] = c.name()
            self._edit_clusters("change cluster color", prof)

    def merge(self, keep, gone):
        prof = self._clustering(self._list_cid)
        new = ET.merge(prof, keep, gone)
        new.update({k: prof[k] for k in ("id", "name", "kind") if k in prof})
        self._hidden.pop(prof["id"], None)
        sessionlog.log("edit", f"clustering {prof['id']}: {prof['names'][gone]!r} merged into {prof['names'][keep]!r}")
        self._edit_clusters(f"merge {prof['names'][gone]} into {prof['names'][keep]}", new, merged=True)

    def set_cluster_shown(self, k, on):
        cid = self._list_cid
        h = self._hidden.setdefault(cid, set())
        (h.discard if on else h.add)(k)
        for r in self._runs_of(cid):
            self.w._overlays.pop(r["id"], None)
        if self.w.active is not None:
            ov = self.w.feature_map(self.w.active)
            if ov is not None:
                self.w.viewer.set_result(ov)

    def examples(self, k):
        """The patches most typical of cluster k on the open slide, as pictures; a click goes there."""
        w = self.w
        r = self._cluster_run()
        prof = self._clustering(self._cid(r))
        if r is None or prof is None or w.feature_store is None:
            return
        s = w.active
        tok = self._tok(s, (r.get("record") or {}).get("mpp"))
        m = w.feature_store.map_by_id(r["map_id"])
        if tok is None or m is None:
            w.notify("Can't show examples: this slide's embeddings are gone")
            return
        raw = np.full(tok["n"], 255, np.uint8)
        k_ = features.keep_mask(tok)
        raw[k_] = m["labels"][tok["rows"][k_], tok["cols"][k_]]
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            pts = ET.examples(prof, tok, raw, k)
            dlg = ExamplesDialog(w, s, pts, tok["px"], prof["names"][k], prof["colors"][k])
        finally:
            QApplication.restoreOverrideCursor()
        dlg.show()

    def cluster_table(self):
        """Every slide's share of each cluster (the newest run per slide), with CSV export."""
        w = self.w
        prof = self._clustering(self._list_cid)
        if prof is None:
            return
        names = {self._key(s): s.name for s in w._library_slides()}
        seen, rows = set(), []
        for r in self._runs_of(prof["id"]):              # newest first
            if r["slide"] in seen or r["slide"] not in names:
                continue
            seen.add(r["slide"])
            cl = (r.get("summary") or {}).get("classes", [])
            rows.append((names[r["slide"]], [c.get("share", 0.0) for c in cl]))
        TableDialog(w, prof, sorted(rows, key=lambda x: x[0].casefold())).show()

    # ---------------------------------------------------------------- similar tissue
    def temp_overlay(self, slide):
        return self._temp[1] if self._temp is not None and self._temp[0] is slide else None

    def clear_temp(self):
        self._temp = None

    def set_pick(self, on):
        vp = self.w.viewer.viewport()
        if on and self._filter is None:
            self._filter = _PickFilter(self)
            vp.installEventFilter(self._filter)
            self.w.viewer.installEventFilter(self._filter)
            self._cursor = vp.cursor()
            vp.setCursor(Qt.CrossCursor)
            self.w.notify("Click the tissue to use as the example. Shift: add. Esc: stop", 4000)
        elif not on and self._filter is not None:
            vp.removeEventFilter(self._filter)
            self.w.viewer.removeEventFilter(self._filter)
            self._filter = None
            vp.setCursor(self._cursor)

    def example_at(self, x, y, add=False):
        s = self.w.active
        tok = self._tok(s) if s is not None else None
        if tok is None:
            return
        idx = ET.tokens_near(tok, x, y)
        if not len(idx):
            self.w.notify("No tissue there", 2000)
            return
        if add and self._sim is not None and self._sim["slide"] is s and self._sim.get("idx") is not None:
            idx = np.union1d(self._sim["idx"], idx)
        self._set_example(s, tok, idx)

    def example_from_shapes(self):
        s = self.w.active
        sel = self.w.tools.annotate.selected_annotations()
        if not sel:
            self.w.notify("Select shapes first (Select tool or the Label tab)", 3000)
            return
        tok = self._tok(s)
        if tok is None:
            return
        idx = ET.tokens_in(tok, [a.geom for a in sel])
        if not len(idx):
            self.w.notify("No tissue patches inside those shapes", 3000)
            return
        self._set_example(s, tok, idx)

    def _set_example(self, s, tok, idx):
        q = ET.example_vector(tok, idx)
        text = f"{_plural(len(idx), 'patch')} on {s.name}".replace("patchs", "patches")
        sessionlog.log("click", f"Explore: similar-tissue example, {text}")
        self._example = {"slide": s, "idx": idx, "q": q, "text": text, "mpp": tok["mpp"]}
        self._apply(s, tok, q, text, idx)

    def _apply(self, s, tok, q, text, idx=None):
        """The heat map of example `q` on slide `s`: worked out on its own thread (tens of ms; the window keeps
        going), shown when ready unless a newer example was asked for meanwhile."""
        self._seq += 1
        seq = self._seq
        ready = self._ready

        def work():
            try:
                sim = ET.similarity(tok, q)
                lo, hi = ET.sim_range(sim)
                layers = ET.sim_layers(tok, sim, lo, hi)
                ready.done.emit((seq, {"slide": s, "tok": tok, "idx": idx, "q": q, "sim": sim, "lo": lo, "hi": hi,
                                       "text": text, "mpp": tok["mpp"], "layers": layers}))
            except Exception as e:                    # shown on the interface thread
                ready.done.emit((seq, e))

        threading.Thread(target=work, name="similar-tissue", daemon=True).start()

    def _sim_ready(self, got):
        seq, sm = got
        if seq != self._seq:                           # a newer example is on its way
            return
        if isinstance(sm, Exception):
            self.w.notify(f"Couldn't work out similar tissue: {sm}", 5000)
            return
        self._sim = sm
        self._heat(full=True)
        self._example_state()

    def _threshold(self):
        sm = self._sim
        return sm["lo"] + (sm["hi"] - sm["lo"]) * self.tab.sim_slider.value() / 100.0

    def _heat(self, full=False):
        sm = self._sim
        if sm is None:
            return
        img = ET.sim_shown(sm["layers"], self._threshold())
        ov = {"image": img, "px": sm["tok"]["px"], "name": "Similar tissue", "profile_id": None, "run": None}
        self._temp = (sm["slide"], ov)
        w = self.w
        if sm["slide"] is not w.active:
            return
        if full:
            w.overlay_buttons["tissue"].setChecked(True)
            w._show_result(w.active)
        else:
            w.viewer.set_result(ov)

    def _example_state(self):
        sm = self._sim
        if sm is None:
            self.tab.set_example(None)
            return
        here = sm["slide"] is self.w.active
        self.tab.set_example(sm["text"] if here else f"Example: {sm['text']}. Score slides to find it on other slides")
        for wd in (self.tab.sim_slider, self.tab.sim_layer, self.tab.sim_keep):
            wd.setEnabled(here)

    def set_threshold(self, v):
        self.tab.sim_value.setText(f"{v}%")
        if self._sim is not None and self._sim["slide"] is self.w.active and not self._slider.isActive():
            self._slider.start()                       # at most every 30 ms while the slider is dragged

    def similar_layer(self):
        """The outlined tissue (at or above Show above) as a new layer, one undo step."""
        w, sm = self.w, self._sim
        if sm is None or sm["slide"] is not w.active:
            return
        s = w.active
        mask = ET.sim_mask(sm["tok"], sm["sim"], self._threshold())
        geom = tissue_model.mask_geometry(mask, sm["tok"]["px"])
        if geom.is_empty:
            w.notify("Nothing above that threshold", 2500)
            return
        doc = w.annotation_doc(s)
        doc.record("make a layer of similar tissue", [])
        lay = anno.Layer(f"Similar tissue ({self.tab.sim_slider.value()}%)", "#f0a030")
        for g in getattr(geom, "geoms", [geom]):
            lay.annos.append(anno.Annotation(g, "polygon"))
        doc.layers.append(lay)
        doc.active = len(doc.layers) - 1
        doc.changed(lay)
        w._show_doc(doc)
        w.notify(f"Made layer {lay.name} ({_plural(len(lay.annos), 'shape')}). Ctrl+Z undoes it", 4000)

    def keep_similar(self):
        """The heat map saved as an analysis run (kind "similar")."""
        w, sm = self.w, self._sim
        if sm is None or sm["slide"] is not w.active:
            return
        s = w.active
        img = ET.sim_image(sm["tok"], sm["sim"], sm["lo"], sm["hi"])
        rec = runs.base_record(s)
        rec.update(backbone=features.MODEL_NAME, mpp=sm["mpp"], example=sm["text"])
        rid = self._done_run(s, "similar", "Similar tissue", rec, img, sm["tok"]["px"])
        self._temp = None
        w._show_result(s)
        w.notify(f"Kept as run {rid}. See the Review tab", 3000)

    def search_slides(self, slides, example=None, mask=None):
        """The example looked for on these slides (a queued job): slides ranked by their best patches, shown in a
        results window with each slide's heat map. `example`: {"q", "text", "mpp"} (a saved job's) instead of the
        one picked now."""
        ex = example or self._example
        if ex is None:
            self._say("Pick an example first")
            return
        q, text = np.asarray(ex["q"], np.float32), ex["text"]
        scale = "fine" if ex["mpp"] < 0.9 else "coarse"
        mask = self.w.mask_now(mask)
        spec = {"how": "similar", "example": {"q": q.tolist(), "text": text, "mpp": float(ex["mpp"])}}
        slides = self.w.embed_slides_ok(slides, scale, mask=mask)
        if not slides:
            return

        def analysis(job, toks):
            hits = []
            for i, (s, t) in enumerate(zip(job.slides, toks)):
                if job._cancel.is_set():
                    raise features.Cancelled()
                job.progress.emit(f"Searching: {s.name}", 0.97 + 0.03 * i / max(1, len(toks)))
                sim = ET.similarity(t, q)
                hits.append((s, ET.slide_score(sim), ET.best_place(t, sim), _hit_picture(s, t, sim)))
            return {"hits": hits}

        def done(result):
            self._hits = sorted(result["hits"], key=lambda h: -h[1])
            self._results = (text, result.get("secs", 0.0))
            self.tab.set_results(len(self._hits))
            self._say(f"Searched {_plural(len(self._hits), 'slide')} in {result.get('secs', 0):.0f} s")
            self.show_results()

        self.w.run_embedding_job("similar", f"Similar tissue in {_plural(len(slides), 'slide')}", slides, scale,
                                 analysis, done, mask=mask, spec=spec)
        sessionlog.log("job", f"Explore similar-tissue search asked: {len(slides)} slides, example {text}")

    def show_results(self):
        """The last search's results window (made again if it was closed)."""
        if not self._hits or self._results is None:
            return
        if self._results_dlg is not None:
            self._results_dlg.close()
        self._results_dlg = ResultsDialog(self, self._results[0], self._hits, self._results[1])
        self._results_dlg.show()

    def open_hit(self, i):
        """A search result: its slide opened at its most similar patch, with the example's heat map."""
        if not (0 <= i < len(self._hits)) or self._example is None:
            return
        s, _score, (x, y), _pic = self._hits[i]
        self._open_example_on(s, (x, y))

    def go_to_example(self):
        """The example's own slide, at the example, with its heat map."""
        ex = self._example
        if ex is None:
            return
        tok = self._tok(ex["slide"], ex["mpp"])
        if tok is None or ex["idx"] is None or not len(ex["idx"]):
            self._open_example_on(ex["slide"], None)
            return
        px = tok["px"]
        xs, ys = (tok["cols"][ex["idx"]] + 0.5) * px, (tok["rows"][ex["idx"]] + 0.5) * px
        self._open_example_on(ex["slide"], ((xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2),
                              max(float(xs.max() - xs.min()), float(ys.max() - ys.min())) / 2)

    def _open_example_on(self, s, at, half=0.0):
        ex, w = self._example, self.w
        w.open_slide(s)
        tok = self._tok(s, ex["mpp"])
        if tok is None:
            w.notify(f"{s.name} has no embeddings at that scale", 3000)
            return
        here = ex["slide"] is s                         # the example's own slide
        self._apply(s, tok, ex["q"], ex["text"] if here else f"like {ex['text']}", ex["idx"] if here else None)
        if at is not None:
            r = max(tok["px"] * 6, half * 1.3)
            from shapely.geometry import box
            w._zoom_to_shape(box(at[0] - r, at[1] - r, at[0] + r, at[1] + r))

    # ---------------------------------------------------------------- slide labels
    def label_slides(self, slides):
        if self.w.slide_labels is None:
            return
        field = self.tab.pr_field.currentText() or "Response"
        LabelsDialog(self.w, list(slides), field).exec()
        self.refresh_fields()

    def refresh_fields(self):
        st = self.w.slide_labels
        fields = [f for f in (st.fields() if st is not None else []) if f != PATIENT]
        self.tab.set_fields(fields)
        self.field_changed()

    def _labelled(self, field):
        """The library's slides with a value for `field`: [(slide, value)]."""
        st = self.w.slide_labels
        if st is None or not field:
            return []
        vals = st.values(field)
        return [(s, vals[self._key(s)]) for s in self.w._library_slides() if self._key(s) in vals]

    def field_changed(self):
        field = self.tab.pr_field.currentText()
        got = self._labelled(field)
        counts = {}
        for _s, v in got:
            counts[v] = counts.get(v, 0) + 1
        if not field:
            self.tab.pr_counts.setText("No labels yet: Labels… gives slides values")
        else:
            parts = ", ".join(f"{v} {n}" for v, n in sorted(counts.items()))
            self.tab.pr_counts.setText(f"{_plural(len(got), 'slide')}: {parts}" if got else "No slides have it")
        self.tab._update_count()

    def can_train(self):
        got = self._labelled(self.tab.pr_field.currentText())
        counts = {}
        for _s, v in got:
            counts[v] = counts.get(v, 0) + 1
        return len(counts) >= 2 and all(n >= 2 for n in counts.values())

    # ---------------------------------------------------------------- MIL classification
    def _models(self):
        """The saved MIL models (DIVA < 0.9's slide-mean prediction models are left out: they can't make the map)."""
        st = self.w.embed_store
        return [it for it in (st.items("prediction") if st is not None else []) if it[3].get("method") == "mil"]

    def train_prediction(self, field=None, scale=None, mask=None):
        """Train a MIL classifier on the slides labeled for `field` (default: the tab's choice)."""
        w = self.w
        field = field or self.tab.pr_field.currentText()
        got = self._labelled(field)
        counts = {}
        for _s, v in got:
            counts[v] = counts.get(v, 0) + 1
        if len(counts) < 2 or min(counts.values()) < 2:
            self._say("Needs two values or more, each on two slides or more")
            return
        scale = scale or self.tab.scale()
        mask = w.mask_now(mask)
        ok = {id(s) for s in w.embed_slides_ok([s for s, _v in got], scale, mask=mask)}
        got = [(s, v) for s, v in got if id(s) in ok]
        counts = {}
        for _s, v in got:
            counts[v] = counts.get(v, 0) + 1
        if len(counts) < 2 or min(counts.values()) < 2:
            self._say("Needs two values or more, each on two slides or more")
            return
        names = sorted({v for _s, v in got}, key=str.casefold)
        slides = [s for s, _v in got]
        y = np.array([names.index(v) for _s, v in got])
        pat = w.slide_labels.values(PATIENT)
        groups = [pat.get(self._key(s)) or f"slide:{self._key(s)}" for s in slides]

        def analysis(job, toks):
            S = []
            for i, (s, t) in enumerate(zip(job.slides, toks)):
                if job._cancel.is_set():
                    raise features.Cancelled()
                job.progress.emit(f"Reading patches: {s.name}", 0.97 + 0.015 * i / max(1, len(toks)))
                S.append(ET.mil_sample(t, seed=i))

            def progress(f):
                if job._cancel.is_set():
                    raise features.Cancelled()
                job.progress.emit("Training and checking", 0.985 + 0.015 * f)
            return {"model": ET.train(S, y, names, groups, progress=progress)}

        def done(result):
            m = result["model"]
            m.update(field=field, scale=scale, mpp=result["mpp"], slides=[s.name for s in slides],
                     colors=ET.class_colors(len(names)))
            if w.embed_store is not None:
                w.embed_store.add("prediction", m, f"{field} {time.strftime('%Y-%m-%d %H:%M')}")
                self.tab.set_models(self._models(), select=m["id"])
            self.model_changed()
            self._say(f"Trained on {_plural(m['n'], 'slide')} in {result.get('secs', 0):.0f} s")
            sessionlog.log("job", f"Explore MIL trained: {field}, {m['n']} slides, AUC {m['auc']:.2f} (chance "
                                  f"{m['chance_auc']:.2f}), {m['right']} of {m['called']} calls right, cut-offs {[round(c, 2) for c in m['cut']]}")

        sessionlog.log("job", f"Explore MIL training asked: {field}, {len(slides)} slides, {names}")
        w.run_embedding_job("predict", f"Train '{field}' on {_plural(len(slides), 'slide')}", slides, scale,
                            analysis, done, mask=mask,
                            spec={"how": "mil_train", "field": field, "scale": scale, "slides": []})

    @staticmethod
    def model_text(m):
        """How well a model did, one line (and a tooltip)."""
        def f(v):
            return "?" if v != v else f"{v:.2f}"
        small = min(m.get("counts") or [0]) < 10
        line = (f"AUC {f(m['auc'])} (chance {f(m['chance_auc'])}), {m['right']} of {m['called']} calls right, "
                f"{m['n'] - m['called']} inconclusive, {_plural(m['n'], 'slide')}"
                if m["auc"] == m["auc"] else f"Too few slides to check, {_plural(m['n'], 'slide')}")
        if small:
            line += ", few slides: a rough guide"
        tip = ("Checked by 5-fold cross-validation (a patient's slides together)\n"
               "Inconclusive: too little tissue specific to one value\n" +
               ", ".join(f"{c} {n}" for c, n in zip(m["classes"], m["counts"])) +
               "\nChance: the same with the labels shuffled")
        return line, tip

    def model_changed(self):
        mid = self.tab.pr_model.currentData()
        m = self.w.embed_store.get(mid) if (mid is not None and self.w.embed_store is not None) else None
        if m is None:
            self.tab.pr_result.setText("")
            self.tab.pr_result.setToolTip("")
        else:
            line, tip = self.model_text(m)
            self.tab.pr_result.setText(line)
            self.tab.pr_result.setToolTip(tip)
        self.tab.pr_result.setVisible(m is not None)
        self.tab._update_count()

    def run_prediction(self, slides, mid=None, mask=None):
        w = self.w
        mid = mid if mid is not None else self.tab.pr_model.currentData()
        m = w.embed_store.get(mid) if (mid is not None and w.embed_store is not None) else None
        if m is None or not slides:
            return
        mask = w.mask_now(mask)
        slides = w.embed_slides_ok(slides, m.get("scale", "coarse"), mask=mask)
        if not slides:
            return
        def analysis(job, toks):
            out = []
            for i, (s, t) in enumerate(zip(job.slides, toks)):
                if job._cancel.is_set():
                    raise features.Cancelled()
                job.progress.emit(f"Classifying: {s.name}", 0.97 + 0.03 * i / max(1, len(toks)))
                sh, c, cls, per = ET.classify(m, t)
                out.append((s, sh, c, ET.specific_image(t, cls, m["colors"]), t["px"], per))
            return {"preds": out}

        def name_of(c):
            return m["classes"][c] if c >= 0 else ET.INCONCLUSIVE

        def colour_of(c):
            return m["colors"][c] if c >= 0 else "#8a8c94"

        def done(result):
            made = []
            for s, sh, c, img, px, per in result["preds"]:
                rec = runs.base_record(s)
                rec.update(backbone=features.MODEL_NAME, mpp=result["mpp"],
                           model={"id": m["id"], "name": m["name"], "n": m["n"], "auc": m["auc"], "field": m["field"],
                                  "method": "mil", "false_rate": m.get("false_rate", ET.FALSE_RATE)})
                cls = [{"name": n, "color": col, "share": float(v)} for n, col, v in zip(m["classes"], m["colors"], sh)]
                pieces = [{"name": name, "predicted": name_of(k), "color": colour_of(k),
                           "share": float(ps[k]) if k >= 0 else float(max(ps))} for name, k, ps in per]
                self._done_run(s, "prediction", m["name"], rec, img, px,
                               {"classes": cls, "predicted": name_of(c), "pieces": pieces, "method": "mil",
                                "trained_on": s.name in (m.get("slides") or [])},
                               secs=result.get("secs"), device=result.get("device"))
                made.append((s, c, sh))
            if len(made) == 1:
                s, c, sh = made[0]
                parts = ", ".join(f"{n} {v * 100:.1f}%" for n, v in zip(m["classes"], sh))
                self._say(f"{s.name}: {name_of(c)}. Specific tissue: {parts}")
            else:
                self._say(f"Classified {_plural(len(made), 'slide')}. See the Review tab for each")
            sessionlog.log("job", "Explore MIL calls: " + "; ".join(
                f"{s.name} {name_of(c)} ({', '.join(f'{v * 100:.1f}%' for v in sh)})" for s, c, sh in made))
            self._show_after([x[0] for x in made])

        w.run_embedding_job("predict", f"Classify '{m['field']}' for {_plural(len(slides), 'slide')}", slides,
                            m.get("scale", "coarse"), analysis, done,
                            open_result=lambda j: w.open_slide(slides[0]), mask=mask,
                            spec={"how": "mil_classify", "model": mid})


HIT_PX = 150                         # a search result's picture: its longer side, in pixels


def _hit_picture(slide, tok, sim):
    """A small picture of the slide with its heat map over it ((h, w, 3) uint8; on the job's thread)."""
    from PIL import Image
    s_mpp = slide.mpp or 0.5
    mpp = max(slide.width, slide.height) * s_mpp / HIT_PX
    rgb = features.read_rgb(slide, 0, 0, slide.width, slide.height, mpp).astype(np.float32)
    heat = ET.sim_image(tok, sim, *ET.sim_range(sim))                    # premultiplied, a pixel per token
    sx, sy = tok["gw"] * tok["px"] / slide.width, tok["gh"] * tok["px"] / slide.height
    w, h = max(1, round(rgb.shape[1] * sx)), max(1, round(rgb.shape[0] * sy))
    heat = np.asarray(Image.fromarray(heat).resize((w, h), Image.BOX), np.float32)
    out = rgb.copy()
    hh, ww = min(h, out.shape[0]), min(w, out.shape[1])
    a = heat[:hh, :ww, 3:4] / 255 * 0.8                                   # the slide still shows a little
    out[:hh, :ww] = out[:hh, :ww] * (1 - a) + heat[:hh, :ww, :3] * 0.8
    return np.clip(out, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- dialogs
class ResultsDialog(chrome.PanelDialog):
    """Similar tissue: the slides searched, most similar first, each with its heat map over a picture of it; a
    double-click opens the slide at its most similar patch. The example stays a click away."""

    def __init__(self, host, text, hits, secs):
        super().__init__(host.w, resizable=True)
        self.setWindowTitle("Morphology search")
        v = QVBoxLayout(self.body)
        v.setContentsMargins(14, 4, 14, 14)
        v.setSpacing(10)
        top = QHBoxLayout()
        top.addWidget(label(f"Example: {text}", "dim", wrap=True), 1)
        go = button("Go to example")
        go.setToolTip("Go to example\nIts slide, at the example")
        go.clicked.connect(host.go_to_example)
        top.addWidget(go)
        v.addLayout(top)
        self.table = t = data_table(QTreeWidget())
        t.setRootIsDecorated(False)
        t.setHeaderLabels(["", "SLIDE", "SCORE"])
        t.setIconSize(QSize(HIT_PX, HIT_PX))
        hd = t.header()
        hd.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hd.setSectionResizeMode(1, QHeaderView.Stretch)
        hd.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        for s, score, _p, pic in hits:
            it = QTreeWidgetItem(["", s.name, f"{score:.2f}"])
            pic = np.ascontiguousarray(pic)
            img = QImage(pic.data, pic.shape[1], pic.shape[0], pic.shape[1] * 3, QImage.Format_RGB888).copy()
            it.setIcon(0, QIcon(QPixmap.fromImage(img)))
            it.setTextAlignment(2, Qt.AlignRight | Qt.AlignVCenter)
            it.setToolTip(1, f"{s.name}\nDouble-click: open it there")
            t.addTopLevelItem(it)
        t.itemDoubleClicked.connect(lambda it, _c: host.open_hit(t.indexOfTopLevelItem(it)))
        v.addWidget(t, 1)
        v.addWidget(label(f"{_plural(len(hits), 'slide')} in {secs:.0f} s, score: its 20 most similar patches, "
                          "double-click to open", "faint", wrap=True))
        self.resize(560, 560)


class ExamplesDialog(chrome.PanelDialog):
    """A cluster's most typical patches on the slide, as pictures; a click goes there."""

    def __init__(self, w, slide, pts, px, name, color):
        super().__init__(w, resizable=True)
        self.setWindowTitle(f"Examples: {name}")
        v = QVBoxLayout(self.body)
        v.setContentsMargins(14, 4, 14, 14)
        v.setSpacing(10)
        if not pts:
            v.addWidget(label("No patches in this cluster on this slide", "dim"))
        g = QGridLayout()
        g.setSpacing(6)
        span = px * 4                                     # each picture: 4 x 4 patches round the point
        out_px = 112
        mpp = (span * (slide.mpp or 0.5)) / out_px
        for i, (x, y) in enumerate(pts):
            try:
                rgb = features.read_rgb(slide, x - span / 2, y - span / 2, span, span, mpp)
            except Exception:
                continue
            rgb = np.ascontiguousarray(rgb)
            img = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.shape[1] * 3, QImage.Format_RGB888).copy()
            b = QToolButton()
            b.setIcon(QIcon(QPixmap.fromImage(img)))
            b.setIconSize(QSize(out_px, out_px))
            b.setToolTip(f"Go there\n({x:,.0f}, {y:,.0f}) px")
            b.setStyleSheet(f"QToolButton {{ border: 2px solid {color}; border-radius: 4px; padding: 0; }}")
            b.clicked.connect(lambda _c=False, x=x, y=y: self._go(w, x, y, span))
            g.addWidget(b, i // 4, i % 4)
        v.addLayout(g)
        self.resize(4 * (out_px + 10) + 40, 3 * (out_px + 10) + 90)

    @staticmethod
    def _go(w, x, y, span):
        from shapely.geometry import box
        w._zoom_to_shape(box(x - span, y - span, x + span, y + span))


class TableDialog(chrome.PanelDialog):
    """Each slide's share of every cluster of a clustering, with CSV export."""

    def __init__(self, w, prof, rows):
        super().__init__(w, resizable=True)
        self.setWindowTitle(f"Slides table: {prof.get('name', 'Clusters')}")
        self.prof, self.rows = prof, rows
        v = QVBoxLayout(self.body)
        v.setContentsMargins(14, 4, 14, 14)
        v.setSpacing(10)
        t = data_table(QTreeWidget())
        t.setRootIsDecorated(False)
        t.setHeaderLabels(["SLIDE"] + [n.upper() for n in prof["names"]])
        t.header().setSectionResizeMode(QHeaderView.ResizeToContents)
        for name, sh in rows:
            it = QTreeWidgetItem([name] + [f"{x * 100:.1f}%" for x in sh])
            for c in range(1, len(sh) + 1):
                it.setTextAlignment(c, Qt.AlignRight | Qt.AlignVCenter)
            t.addTopLevelItem(it)
        v.addWidget(t, 1)
        if not rows:
            v.addWidget(label("Not run on any slide yet", "dim"))
        h = QHBoxLayout()
        h.addWidget(label(f"{_plural(len(rows), 'slide')}, share of each slide's tissue", "faint"))
        h.addStretch()
        exp = button("Export CSV…")
        exp.clicked.connect(self.export)
        exp.setEnabled(bool(rows))
        h.addWidget(exp)
        v.addLayout(h)
        self.resize(min(900, 220 + 90 * len(prof["names"])), 420)

    def export(self):
        from . import dialogs
        path = dialogs.save_file(self, "Export CSV", "csv", f"{self.prof.get('name', 'clusters')}.csv", "CSV (*.csv)")
        if path:
            write_table_csv(path, self.prof, self.rows)
            from . import exports
            exports.record("Clusters CSV", f"slides table of {self.prof.get('name', 'a clustering')}", [path],
                           [name for name, _sh in self.rows])


def write_table_csv(path, prof, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.writer(f)
        wr.writerow(["# clustering", prof.get("name", "")])
        wr.writerow(["slide"] + list(prof["names"]))
        for name, sh in rows:
            wr.writerow([name] + [f"{x:.6f}" for x in sh])


class LabelsDialog(chrome.PanelDialog):
    """Slide labels: pick or type a label name; each slide's value and patient, edited in the table (saved as
    typed). The slides listed: those given, and those with a value already."""

    def __init__(self, w, slides, field):
        super().__init__(w, resizable=True)
        self.setWindowTitle("Slide labels")
        self.w, self.store = w, w.slide_labels
        self._given = list(slides)
        v = QVBoxLayout(self.body)
        v.setContentsMargins(14, 4, 14, 14)
        v.setSpacing(10)
        top = QHBoxLayout()
        top.addWidget(label("Label", "kvKey"))
        self.field = QComboBox()
        self.field.setEditable(True)
        fields = [f for f in self.store.fields() if f != PATIENT]
        self.field.addItems(fields or ["Response"])
        self.field.setCurrentText(field if field else (fields[0] if fields else "Response"))
        self.field.setToolTip("Label\nPick one, or type a new name")
        self.field.currentTextChanged.connect(lambda _t: self.fill())
        top.addWidget(self.field, 1)
        v.addLayout(top)
        self.table = data_table(QTreeWidget())
        self.table.setRootIsDecorated(False)
        self.table.setHeaderLabels(["SLIDE", "VALUE", "PATIENT"])
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed
                                   | QAbstractItemView.SelectedClicked)
        hd = self.table.header()
        hd.setSectionResizeMode(0, QHeaderView.Stretch)
        hd.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        hd.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.table.itemChanged.connect(self._edited)
        v.addWidget(self.table, 1)
        h = QHBoxLayout()
        add = button("Add slides…")
        add.clicked.connect(self.add_slides)
        setv = button("Set value…")
        setv.setToolTip("Set value\nFor the selected slides")
        setv.clicked.connect(lambda: self.set_many(1))
        setp = button("Set patient…")
        setp.setToolTip("Set patient\nFor the selected slides")
        setp.clicked.connect(lambda: self.set_many(2))
        for b in (add, setv, setp):
            h.addWidget(b)
        h.addStretch()
        done = button("Done", primary=True)
        done.clicked.connect(self.accept)
        h.addWidget(done)
        v.addLayout(h)
        v.addWidget(label("Double-click a value to type it. Empty: no value", "faint"))
        self._quiet = False
        self.fill()
        self.resize(560, 520)

    def _name(self):
        return self.field.currentText().strip()

    def fill(self):
        f = self._name()
        vals = self.store.values(f) if f else {}
        pat = self.store.values(PATIENT)
        keyed = {self.w._cell_key(s): s for s in self.w._library_slides()}
        keys = list(dict.fromkeys([self.w._cell_key(s) for s in self._given] + [k for k in vals if k in keyed]))
        self._quiet = True
        try:
            self.table.clear()
            for k in keys:
                s = keyed.get(k)
                it = QTreeWidgetItem([s.name if s is not None else k, vals.get(k, ""), pat.get(k, "")])
                it.setFlags(it.flags() | Qt.ItemIsEditable)
                it.setData(0, Qt.UserRole, k)
                self.table.addTopLevelItem(it)
        finally:
            self._quiet = False

    def _edited(self, it, col):
        if self._quiet or col == 0:
            if col == 0 and not self._quiet:            # the slide's name isn't editable here: put it back
                self.fill()
            return
        f = self._name() if col == 1 else PATIENT
        if f:
            self.store.set([it.data(0, Qt.UserRole)], f, it.text(col))

    def add_slides(self):
        from .pickers import SlidePicker
        dlg = SlidePicker(self.w.library.roots if self.w.library is not None else [], [], self,
                          from_db=lambda: self.w.slides.selected_slides() or self.w.slides.visible_slides())
        if dlg.exec():
            self._given += dlg.chosen()
            self.fill()

    def set_many(self, col):
        items = self.table.selectedItems()
        rows = list(dict.fromkeys(self.table.indexOfTopLevelItem(i) for i in items))
        if not rows:
            return
        what = "Value" if col == 1 else "Patient"
        text, ok = chrome.get_text(self, f"Set {what.lower()}", what, "")
        if not ok:
            return
        f = self._name() if col == 1 else PATIENT
        if f:
            self.store.set([self.table.topLevelItem(r).data(0, Qt.UserRole) for r in rows], f, text)
            self.fill()
