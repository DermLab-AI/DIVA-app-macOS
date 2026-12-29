"""What the Train tab asks of the main window: the open slides and their annotations, the
database of models, training and running jobs, and the Live Preview of a model."""

import base64
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from PySide6.QtCore import QObject, QTimer, Signal

from .annotations import rectangle
from . import analyze, area_helper, cells as cell_rows, live_preview, nuclei, nucleus_training, phenotype, resources, runs, sessionlog, tissue_model
from .viewer import DATABASE


class PhenotypeTrainJob(QObject):
    progress = Signal(str, float)
    curve = Signal(object)
    stage = Signal(str)
    snapshot = Signal(object, str)
    finished = Signal(object, object, object)
    failed = Signal(str)

    def __init__(self, model, labelled, classes, initial):
        super().__init__()
        self.model = model
        self.labelled, self.classes, self.initial = labelled, classes, initial
        self._finish = threading.Event()
        self._startup_lock = threading.Lock()
        self._started_training = threading.Event()
        self._cancel = threading.Event()
        self._flags = None
        self.thread = None

    def start(self):
        area_helper.close()                              # (training wants the graphics card's memory)
        self.thread = threading.Thread(target=self._run, name="phenotype-train", daemon=True)
        self.thread.start()

    def _flag(self, name):
        flags = self._flags
        if flags is not None:
            try:
                (flags / name).touch()
            except FileNotFoundError:
                pass                                 # worker shut down before this click arrived

    def cancel(self):
        self._cancel.set()
        self._flag("cancel")

    def finish_now(self):
        """Return True if Stop canceled startup instead of requesting an epoch boundary."""
        with self._startup_lock:
            self._finish.set()
            if self._started_training.is_set():
                self._flag("stop")
                return False
            self.cancel()
            return True

    def _train_worker(self, samples, on_device, on_epoch):
        """Send sampled crops to the same Python environment used by deep area training."""
        classes, patches, labels, counts, val_patches, val_labels, slides = samples
        with tempfile.TemporaryDirectory(prefix="diva_phenotype_") as tmp:
            folder = Path(tmp)
            head = {f"head.{key}": value for key, value in (self.initial or {}).items()}
            np.savez(folder / "samples.npz", classes=np.asarray(classes), patches=patches, labels=labels,
                     counts=counts, val_patches=val_patches, val_labels=val_labels, slides=slides,
                     **head)
            self._flags = folder
            try:
                for python in dict.fromkeys((tissue_model.train_python(), sys.executable)):
                    if self._cancel.is_set():
                        raise InterruptedError
                    device, error = None, None
                    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
                    with (folder / "stderr.txt").open("w+", encoding="utf-8", errors="replace") as stderr:
                        try:
                            worker = subprocess.Popen(
                                [python, "-u", "-m", "workbench.phenotype_worker", str(folder)],
                                cwd=Path(__file__).resolve().parent.parent, stdout=subprocess.PIPE, stderr=stderr,
                                text=True, encoding="utf-8", errors="replace", creationflags=flags)
                        except OSError as e:
                            error = str(e)
                        else:
                            try:
                                with worker.stdout:
                                    for line in worker.stdout:
                                        if self._cancel.is_set():
                                            # Drain until the worker sees its cancel flag and releases its files.
                                            continue
                                        try:
                                            event = json.loads(line)
                                        except ValueError:
                                            continue
                                        if "device" in event:
                                            device = event["device"]
                                            on_device(device)
                                        elif "epoch" in event:
                                            with np.load(io.BytesIO(base64.b64decode(event["head"])),
                                                         allow_pickle=False) as data:
                                                weights = {key: data[key] for key in data.files}
                                            on_epoch(event["epoch"], event["loss"], event["val_loss"],
                                                     event["scores"], weights)
                                        elif "note" in event:
                                            sessionlog.log("job", event["note"])
                                        elif "error" in event:
                                            error = event["error"]
                                            if event.get("trace"):
                                                sessionlog.log("job", "Phenotyper trainer stopped:\n" + event["trace"])
                                exit_code = worker.wait()
                                if self._cancel.is_set():
                                    raise InterruptedError
                                if exit_code == 0 and device is not None:
                                    return
                            finally:
                                if worker.poll() is None:
                                    worker.terminate()
                                    worker.wait()
                        if error is None:
                            stderr.seek(0)
                            lines = stderr.read().splitlines()
                            sessionlog.log("job", "Phenotyper trainer stopped:\n" + "\n".join(lines[-60:]))
                            error = lines[-1] if lines else "The phenotyper training process stopped."
                    if self._cancel.is_set():
                        raise InterruptedError
                    if device is not None or python == sys.executable:
                        raise RuntimeError(error)
                    sessionlog.log("job", f"Phenotyper training environment failed to start: {error}")
            finally:
                self._flags = None

    def _run(self):
        t0 = time.monotonic()
        curve = {"train": [], "val": [], "acc": [], "t": []}
        metrics = {}
        best_head = best_score = checkpoint = None
        last_epoch, latest_head = 0, None
        worker_at, said_at, name = None, [0.0], self.model.get("name")
        ended = {}
        resources.steps_begin()

        def on_epoch(epoch, loss, val_loss, scores, head):
            nonlocal best_head, best_score, checkpoint, last_epoch, latest_head
            last_epoch, latest_head = epoch, head
            scores = dict(scores)
            state = scores.pop("state", None)
            if scores.get("why"):
                ended["why"] = scores.pop("why")
            secs = time.monotonic() - t0
            if epoch == 1:
                sessionlog.log("job", f"Phenotyper first epoch finished {secs:.1f} s after Start")
            if time.monotonic() - said_at[0] >= tissue_model.LOG_EVERY:
                said_at[0] = time.monotonic()           # now and then: how far it is, should it end badly
                sessionlog.log("job", f"training '{name}': epoch {epoch:,}, training loss {loss:.4g}, validation loss "
                                      + (f"{val_loss:.4g}" if val_loss is not None else "none"))
            if val_loss is not None and np.isfinite(val_loss) and (
                    checkpoint is None or val_loss < checkpoint["loss"]):
                best_head, best_score = head, dict(scores)
                checkpoint = {"epoch": epoch, "loss": val_loss, "time": secs}
            curve["train"].append(loss)
            curve["val"].append(val_loss)
            curve["acc"].append(scores.get("accuracy"))
            curve["t"].append(secs)
            if len(curve["t"]) > 512:
                for key, values in curve.items():
                    curve[key] = values[:-1:2] + values[-1:]
            shown = {key: values.copy() for key, values in curve.items()}
            if checkpoint is not None:
                shown["checkpoint"] = dict(checkpoint)
            self.curve.emit(shown)
            self.snapshot.emit(head, f"Epoch {epoch:,}")
            self.progress.emit(f"Epoch {epoch:,}" + (f", {state}" if state else "") + f", {metrics['device']}", -1)

        def training(device):
            with self._startup_lock:
                if self._cancel.is_set():
                    return
                metrics["device"] = device
                self._started_training.set()
                self.stage.emit("training")
                self.progress.emit(f"Training phenotyper on {device}…", 0.0)
                sessionlog.log("job", f"Cell phenotyping training on {device} "
                                      f"(worker startup {time.monotonic() - worker_at:.1f} s)")

        try:
            self.progress.emit("Reading labeled nuclei…", -1)
            by_file = {}
            for slide, xy, labels in self.labelled:
                first, centres, names = by_file.setdefault(tissue_model.source_image(slide), (slide, [], []))
                centres.append(xy)
                names.extend(labels)
            sources = []
            for slide, centres, labels in by_file.values():
                xy = np.concatenate(centres)
                if self._cancel.is_set():
                    raise InterruptedError
                slide.open()
                if slide.error:
                    raise ValueError(f"{slide.name}: {slide.error}")
                try:
                    reader, scale = phenotype.slide_reader(slide)
                except ValueError as e:
                    raise ValueError(f"{slide.name}: {e}") from e
                sources.append((reader, xy, scale, labels))
            train, valid, how = phenotype.validation_split(
                sources, self.classes, self.model.get("val_share", 20) / 100,
                self.model.get("val_mode", "areas"), cancel=self._cancel.is_set)
            if not valid and self.model.get("val_mode", "areas") != "off":
                raise ValueError(f"{how}. Set Validation to Off")
            metrics.update(validated_on=how, validation_cells=0)
            if valid:
                self.stage.emit("validation")
                self.progress.emit("Reading training and held-out crops…", -1)
            with resources.timed("reading the labeled cells"):
                samples = phenotype.prepare_samples(train, valid, classes=self.classes, cancel=self._cancel.is_set)
            metrics["validation_cells"] = len(samples[5])
            worker_at = time.monotonic()
            sessionlog.log("job", f"Phenotyper prepared {len(samples[2]):,} training and "
                                  f"{len(samples[5]):,} validation crops in {worker_at - t0:.1f} s")
            if not self._cancel.is_set():
                self.progress.emit("Starting the training worker…", -1)
            with resources.timed("training"):
                self._train_worker(samples, training, on_epoch)
            if self._cancel.is_set():
                raise InterruptedError
            if latest_head is None:
                raise RuntimeError("Training stopped before completing an epoch.")
            if self._finish.is_set():
                curve["stop"] = ["Stopped after this epoch"]
            elif ended.get("why"):
                curve["stop"] = ["Step limit"]
                metrics["stopped"] = ended["why"]
            if checkpoint is not None:
                head = best_head
                metrics.update(best_score, validation_loss=checkpoint["loss"], saved_epoch=checkpoint["epoch"])
                curve["checkpoint"] = checkpoint
            else:
                head = latest_head
                metrics["saved_epoch"] = last_epoch
                curve["checkpoint"] = {"epoch": last_epoch, "loss": curve["train"][-1], "time": curve["t"][-1],
                                       "of": "train"}
                if valid:
                    metrics["validated_on"] = "No finite validation loss"
            secs = time.monotonic() - t0
            sessionlog.log("job", f"training '{name}' details: {last_epoch:,} epochs in {secs:.1f} s on "
                                  f"{metrics.get('device')}, learning rate {phenotype.LR:g} at the start, saved epoch "
                                  f"{metrics['saved_epoch']:,}" + (
                                      f", lowest validation loss {checkpoint['loss']:.4g} at {checkpoint['time']:.0f} s, "
                                      f"last {curve['val'][-1]:.4g}" if checkpoint is not None and curve["val"][-1] is not None else "")
                                  + (f", accuracy {metrics['accuracy']:.3f}" if metrics.get("accuracy") else "")
                                  + f" ({metrics.get('validated_on')})")
            sessionlog.log("job", f"training '{name}' steps: {resources.steps_text(resources.steps_end(), secs)}")
        except InterruptedError:
            self.failed.emit("Canceled")
        except Exception as e:
            sessionlog.failure(f"training {name!r}", e)
            self.failed.emit(str(e))
        else:
            self.finished.emit(head, curve, metrics)


class PhenotypeRunJob(QObject):
    progress = Signal(str, float)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, model, slide, points, region=None):
        super().__init__()
        self.model, self.slide, self.points, self.region = model, slide, points, region
        self._cancel = threading.Event()
        self.thread = None

    def start(self):
        self.thread = threading.Thread(target=self._run, name="phenotype-run", daemon=True)
        self.thread.start()

    def cancel(self):
        self._cancel.set()

    def _run(self):
        t0 = time.monotonic()
        resources.steps_begin()
        try:
            with resources.timed("opening the slide"):
                self.slide.open()
            if self.slide.error:
                raise ValueError(self.slide.error)
            read, scale = phenotype.slide_reader(self.slide)
            if self.points is None:
                self.progress.emit("Finding nuclei…", 0.0)
                x, y, _ = nuclei.detect(
                    self.slide, nuclei.DEFAULT, region=self.region, cancel=self._cancel, use_mask=self.region is None,
                    mpp=self.model.get("nucleus_mpp"),
                    progress=lambda frac, n: self.progress.emit(f"Finding nuclei: {n:,}", frac * .5))
                base = .5
            else:
                x, y = self.points["cx"], self.points["cy"]
                if self.region is not None:
                    x0, y0, width, height = self.region
                    keep = (x >= x0) & (x < x0 + width) & (y >= y0) & (y < y0 + height)
                    x, y = x[keep], y[keep]
                base = 0.0
            if isinstance(self.region, runs.LayerArea):
                keep = self.region.inside(x, y)
                x, y = np.asarray(x)[keep], np.asarray(y)[keep]
            if self._cancel.is_set():
                raise InterruptedError
            self.progress.emit(f"Classifying {len(x):,} nuclei…", base)
            last = -1

            def progress(done, total):
                nonlocal last
                pct = int(100 * done / total)
                if pct != last:
                    last = pct
                    self.progress.emit(f"Classifying nuclei: {done:,} of {total:,}", base + (1 - base) * done / total)

            classifier = phenotype.Classifier.from_weights([c["name"] for c in self.model["classes"]],
                                                            self.model["head"])
            prob = classifier.predict(read, np.column_stack((x, y)), scale, self._cancel.is_set, progress)
            labels, score = phenotype.call(prob, phenotype.cutoff_of(self.model))
            device = classifier.device
            if self._cancel.is_set():
                raise InterruptedError
            summary, objects = runs.label_stats(x, y, labels, score, self.model["classes"])
        except Exception as e:
            if not self._cancel.is_set():
                sessionlog.failure(f"running {self.model.get('name')!r} on {self.slide.name}", e)
            self.failed.emit("Canceled" if self._cancel.is_set() else str(e))
        else:
            secs = time.monotonic() - t0
            self.finished.emit({"summary": summary, "objects": objects, "slide": self.slide, "secs": secs,
                                "device": device, "steps": resources.steps_text(resources.steps_end(), secs)})


class TrainHost:
    """What the Train tab asks of the main window (see train_tab.TrainTab). Also the Live Preview of its model
    (live_preview.py): the box shows the open model on the slide under it, at the model's resolution, redrawn with
    every refit / snapshot while it trains; label edits while it trains go to the job (they join it)."""

    def __init__(self, win):
        self.w = win
        self.engine = None
        self._snapped = None           # (model id, µm/px, slide) the view last snapped to
        self._queued = 0               # runs put in the queue so far
        self._preview_epoch = ""
        self._job_head = None          # the training job's newest snapshot
        self._sent = None              # the trained part last given to the engine
        self._note = ""
        self._det_heads = {}           # cell detection: {detector: its (fixed) "head"} for the Live Preview
        self._read = None              # (model id, what its last training read): Continue carries on from it
        self._min_area_timer = QTimer(win, singleShot=True, interval=400, timeout=self.preview_refresh)
        self._label_timer = QTimer(win, singleShot=True, interval=700, timeout=self._send_labels)
        self._cell_catalog = {}
        self._dots = {}                # slide key: where its dots are (training a detector)
        self._cell_timer = QTimer(win, singleShot=True, interval=350, timeout=self._refresh_cell_training)
        v = win.viewer
        v.tuningChanged.connect(lambda _d: self.preview_refresh())
        self._target_timer = QTimer(win, singleShot=True, interval=180, timeout=self._refresh_run_target)
        for bar in (v.horizontalScrollBar(), v.verticalScrollBar()):
            bar.valueChanged.connect(lambda _: self._target_timer.start())
        v.zoomChanged.connect(lambda _: self._target_timer.start())

    def _refresh_run_target(self):
        tab = self.w.tools.ai
        if tab.isVisible() and tab.is_phenotype() and not tab._busy:
            tab._refresh_run_target()

    # ---- Live Preview
    def _training(self, m):
        job = self.w.tissue_job
        return job if isinstance(job, tissue_model.TrainJob) and m is not None and job.model.get("id") == m.get(
            "id") else None

    def preview_refresh(self):
        """Show (or stop showing) the open model in the Live Preview box: called when the box, the view, the model
        or the job changes."""
        w = self.w
        w._refresh_live()                               # the Live Preview's buttons: a model open or not
        v, m = w.viewer, w.tools.ai.model
        job = self._training(m)
        if job is not None:
            job.set_live(v.tuning_visible)
        phen_training = (isinstance(w.tissue_job, PhenotypeTrainJob) and m is not None
                         and w.tissue_job.model.get("id") == m.get("id"))
        trained = bool(m and m.get("trained") and m.get("head") is not None)
        cells = m is not None and m.get("kind") == "cells"
        if cells:
            trained = nuclei.available(m.get("detector") or nuclei.DEFAULT) is not None
        if not (v.tuning_visible and v.slide is not None and m is not None):
            if v.lp_snap:
                v.lp_snap = False
                v.unlock_zoom()                         # the box closed: zoom freely again
                v.set_tuning_size(live_preview.TUNE_DEFAULT)
                v.set_tuning_preview(None, None, "")
                if self.engine is not None:
                    self.engine.clear()
                self._sent = None
                self._snapped = None                    # opening it again snaps again
            return
        # the box open with a model: the view at the model's resolution, its zoom held there
        v.lp_snap = True
        v.set_tuning_size(live_preview.BOX_PX)
        mpp = nuclei.model_mpp(m) if cells else float(m.get("mpp", 2.0))
        key = (m.get("id"), mpp, id(v.slide))
        if key != self._snapped:                        # a new model, resolution or slide: to its resolution
            self._snapped = key
            sessionlog.log("preview", f"'{m['name']}' at {mpp:g} µm/px on {v.slide.name} (zoom locked)")
            self.snap()
            return                                      # (the zoom changes the box: asks again)
        self._note = f"{m['name']}, {mpp:g} µm/px"
        if not ((job is not None or phen_training or trained) and (cells or len(m.get("classes") or []) >= 2)):
            v.set_tuning_preview(None, None, self._note + ", shows here once it trains")
            return
        if self.engine is None:
            self.engine = live_preview.PreviewEngine()
            self.engine.ready.connect(self._preview_ready)
        head = self._job_head if job is not None or phen_training else m["head"]
        if cells:
            key = m.get("detector") or nuclei.DEFAULT
            dist, own = float(m.get("min_dist") or 0), self.detector_head(m)
            head = self._det_heads.setdefault((key, dist, nuclei.head_version(own)),
                                              {"detector": key, "min_dist": dist, "head": own,
                                               "mpp": nuclei.model_mpp(m)})
        tab = w.tools.ai
        self._note = f"{m['name']}, {mpp:g} µm/px" + (", training" if job is not None or phen_training else "")
        if head is None:
            v.set_tuning_preview(None, None, self._note + ": shows with the first fit")
            return
        give = head if head is not self._sent else None
        self._sent = head
        model = {"kind": m.get("kind"), "mpp": mpp, "classes": m.get("classes") or [],
                 "min_area": m.get("min_area") or 0, "unsure": tab.unsure_box.isChecked(),
                 "cutoff": m.get("cutoff"), "nucleus_mpp": m.get("nucleus_mpp")}
        if model["kind"] == "phenotype":
            saved = (m.get("metrics") or {}).get("saved_epoch")
            model["checkpoint"] = self._preview_epoch if phen_training else f"Saved epoch {saved:,}" if saved else ""
            rect = v.tuning_scene_rect().toAlignedRect()
            points, source_id, _description = self._phenotype_input(v.slide, rect.getRect(), m)
            if points is not None:
                model["nucleus_run"] = source_id
                model["points"] = points
        self.engine.request(v.slide, v.tuning_scene_rect(), model, head=give)

    def _preview_ready(self, out):
        note = ", ".join(x for x in (out.get("checkpoint"), self._note, out.get("note")) if x)
        self.w.viewer.set_tuning_preview(out.get("image"), out.get("rect"), note)

    def snap(self):
        """The view to the model's resolution (one screen pixel per model pixel), the box where it was."""
        w = self.w
        m = w.tools.ai.model
        if m is None or w.viewer.slide is None:
            return
        mpp = nuclei.model_mpp(m) if m.get("kind") == "cells" else m.get("mpp", 2.0)
        w.viewer.snap_tuning(live_preview.model_scale(w.viewer.slide, mpp))
        self.preview_refresh()

    def _snapshot(self, head, checkpoint=""):
        already_requested = self._sent is not None and self._sent is self._job_head
        self._job_head, self._preview_epoch = head, checkpoint
        if self._preview_epoch and already_requested and self.engine is not None and self.w.viewer.tuning_visible:
            self._sent = self._job_head
            self.engine.set_head(self._job_head, self._preview_epoch)
        else:
            self.preview_refresh()

    # ---- labels changed while training: they join the running job
    def labels_edited(self):
        if self._training(self.w.tools.ai.model) is not None:
            self._label_timer.start()
        if self.w.tools.ai.trains_detector() and self.w.tools.ai.isVisible():
            self._cell_timer.start()                   # (the areas its dots count in)

    def _send_labels(self):
        w, tab = self.w, self.w.tools.ai
        job = self._training(tab.model)
        s = w.active
        if job is None or s is None or w._store is None:
            return
        self._sync()
        tab._rebuild()
        slides = tab.training_slides()
        if not any(t is s for t in slides):
            return
        source = tissue_model.source_image(s)
        geoms = self._area_regions([t for t in slides if tissue_model.source_image(t) == source],
                                   tab._links)[0][1]
        sessionlog.log("job", f"changed labels on {s.name} sent to the training")
        job.update_labels(s, geoms)

    def _sync(self):
        """Pending annotation edits written, so the database is what the user sees."""
        w = self.w
        if hasattr(w, "_save_check"):                  # (not while the window is still being built)
            w.save_annotations()
        if w._store is not None:
            w._store.flush()

    def library(self):
        return (self.w.library.roots if self.w.library is not None else DATABASE, getattr(self.w, "active", None))

    def slide_key(self, s):
        return self.w._cell_key(s)

    def library_slides(self):
        return self.w._library_slides()

    def active_slide(self):
        return getattr(self.w, "active", None)

    def cell_labels_edited(self, key):
        self._cell_catalog.pop(key, None)
        self._dots.pop(key, None)
        tab = self.w.tools.ai
        if (tab.is_phenotype() or tab.trains_detector()) and (tab.isVisible() or self.w.viewer.tuning_visible):
            self._cell_timer.start()

    def _refresh_cell_training(self):
        tab = self.w.tools.ai
        if tab.isVisible() and (tab.is_phenotype() or tab.trains_detector()) and not tab._busy:
            tab.refresh_counts()
        elif tab.is_phenotype():
            self.preview_refresh()

    def cell_catalog(self):
        """Slides with human-labeled cells and their painted class counts."""
        w = self.w
        if w.cell_store is None:
            return []
        stored = w.cell_store.slide_keys()
        out = []
        for slide in self.library_slides():
            key = self.slide_key(slide)
            opened = id(slide) in w.cell_sets
            if not opened and key not in stored:
                continue
            if key not in self._cell_catalog:
                cs = (w.cell_sets[id(slide)] if opened else w.cell_store.latest(key, getattr(slide, "mpp", None)))
                self._cell_catalog[key] = [] if cs is None else [
                    (i, c[0], c[1], int(n)) for i, (c, n) in enumerate(zip(cs.classes, phenotype.label_counts(cs)))
                    if n]
            rows = self._cell_catalog[key]
            if rows:
                out.append((slide, rows))
        return out

    def _labelled_for_phenotype(self, tab, names):
        w = self.w
        matched = {tissue_model._cf(name): name for name in names}
        slides, labelled = [], []
        for slide in tab.training_slides():
            cs = w.cell_set(slide)
            if cs is None:
                continue
            xy, labels = phenotype.human_labels(cs)
            mapped = [matched.get(tissue_model._cf(label)) for label in labels]
            keep = [name is not None for name in mapped]
            if any(keep):
                slides.append(self.slide_key(slide))
                labelled.append((slide, xy[keep], [name for name in mapped if name is not None]))
        return slides, labelled

    def phenotype_validation(self, model, labelled=None):
        """Plan the same split as the trainer, without reading image crops."""
        names = [c["name"] for c in model["classes"]]
        if labelled is None:
            _, labelled = self._labelled_for_phenotype(self.w.tools.ai, names)
        groups = {}
        for slide, xy, labels in labelled:
            item = groups.setdefault(tissue_model.source_image(slide), (slide.mpp or phenotype.MPP, [], []))
            item[1].append(xy)
            item[2].extend(labels)
        sources = [(None, np.concatenate(xy), mpp / phenotype.MPP, labels) for mpp, xy, labels in groups.values()]
        if not sources:
            return [], [], "No calibrated labeled images"
        return phenotype.validation_split(sources, names, model.get("val_share", 20) / 100,
                                          model.get("val_mode", "areas"))

    def _train_phenotype(self, m, resume):
        w, tab = self.w, self.w.tools.ai
        names = [c["name"] for c in m["classes"]]
        slides, labelled = self._labelled_for_phenotype(tab, names)
        settings = m.copy()
        if m.get("val_mode", "areas") != "off":
            _train, valid, reason = self.phenotype_validation(m, labelled)
            if not valid:
                if not self.confirm("No validation split", f"{reason}. Change Validation, or train "
                                    "without validation and save the last completed epoch.", "Train without validation"):
                    return
                settings["val_mode"] = "off"
        job = PhenotypeTrainJob(settings, labelled, names, m.get("head") if resume else None)
        job.progress.connect(tab.set_progress)
        job.stage.connect(tab.set_stage)
        job.curve.connect(tab.show_curve)
        job.snapshot.connect(self._snapshot)
        job.failed.connect(self._failed)
        job.finished.connect(lambda head, curve, metrics: self._phenotype_trained(m, slides, head, curve, metrics))
        self._job_head = m.get("head") if resume else None
        self._preview_epoch = ""
        w.tissue_job = job
        # The job owns a settings snapshot; the open model is tracked separately by ID.
        tab.set_busy(True, "Starting…")
        tab.show_curve({})
        job.start()                                 # (training never opens the Live Preview: it locks the zoom)

    def _phenotype_trained(self, m, slides, head, curve, metrics):
        w, tab = self.w, self.w.tools.ai
        w.tissue_job = None
        self._job_head = None
        m.update(head=head, slides=slides, trained=True, stale=False, metrics=metrics, curve=curve,
                 trained_at=time.time())
        if w.model_store is not None:
            w.model_store.save(m)
        tip = (f"{metrics['validation_cells']:,} validation cells, {metrics['validated_on']}"
               if metrics["validation_cells"] else metrics["validated_on"])
        saved = metrics["saved_epoch"]
        score = metrics.get("validation_loss")
        if score is not None:
            tip = f"Lowest validation loss {score:.4g}, {tip}"
        else:
            tip = f"Last completed epoch, {tip}"
        tab.set_busy(False, f"Saved epoch {saved:,}", f"{metrics.get('device', 'CPU')}, {tip}")
        tab.refresh_counts()
        w.notify(f"Trained '{m['name']}', saved epoch {saved:,}")

    # ---- training a nucleus detector on the dots in a checked area of each slide
    def _slide_dots(self, slide):
        """Where the slide's dots are, (n, 2) level-0 px: any class, Unassigned too."""
        w, key = self.w, self.slide_key(slide)
        if key not in self._dots:
            cs = (w.cell_sets[id(slide)] if id(slide) in w.cell_sets else
                  w.cell_store.latest(key, getattr(slide, "mpp", None)) if w.cell_store is not None else None)
            if cs is None:
                self._dots[key] = np.zeros((0, 2))
            else:
                d = cs.data
                d = d[((d["flags"] & cell_rows.DELETED) == 0) & cs.counted()[d["cls"]]]     # (not hidden runs)
                xy = np.column_stack((d["x"], d["y"])).astype(np.float64)
                if len(np.unique(d["cls"])) > 1:         # two shown runs over each other: a nucleus counts once
                    from scipy.spatial import cKDTree
                    pairs = cKDTree(xy).query_pairs(cell_rows.NUCLEUS_MATCH_UM / (cs.mpp or 0.5), output_type="ndarray")
                    pairs = pairs[d["cls"][pairs[:, 0]] != d["cls"][pairs[:, 1]]]
                    keep = np.ones(len(xy), bool)
                    for a, b in pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))].tolist():
                        if keep[a]:
                            keep[b] = False
                    xy = xy[keep]
                self._dots[key] = xy
        return self._dots[key]

    def dot_sources(self, m, slides):
        """nucleus_training.Source of each slide: its chosen layer's area and its dots."""
        if self.w._store is None:
            return []
        self._sync()
        layers = m.get("dot_layers") or {}
        out = []
        for s in slides:
            key = self.slide_key(s)
            area = tissue_model.class_regions(self.w._store, key, [[layers[key]]])[0]
            out.append(nucleus_training.Source(s, area, self._slide_dots(s)))
        return out

    @staticmethod
    def dot_split(m, sources):
        """The split training will use: (nucleus_training.Split, training dots, kept-back dots)."""
        split = nucleus_training.Split(nucleus_training.regroup(sources), m.get("val_share", 20) / 100,
                                       m.get("val_mode", "areas"))
        return (split, *nucleus_training.counts(sources, split))

    def _train_detector(self, m):
        w, tab = self.w, self.w.tools.ai
        slides = tab.training_slides()
        for s in slides:                                # (their resolution is known once open)
            s.open()
        sources = self.dot_sources(m, slides)
        settings = dict(m)
        split, n_train, n_held = self.dot_split(m, sources)
        if m.get("val_mode", "areas") != "off" and not split.checked:
            if not self.confirm("No validation split", f"{split.how}.\n\nTrain without checking it?",
                                "Train without validation"):
                return
            settings["val_mode"] = "off"
        job = nucleus_training.DetectorTrainJob(settings, sources)
        sessionlog.log("job", f"training '{m['name']}' (nucleus detector) started: {n_train:,} dots, {n_held:,} kept "
                              f"back, slides {[s.name for s in slides]}")
        job.progress.connect(tab.set_progress)
        job.stage.connect(tab.set_stage)
        job.curve.connect(tab.show_curve)
        job.failed.connect(self._failed)
        keys = [self.slide_key(s) for s in slides]
        job.finished.connect(lambda head, curve, metrics: self._detector_trained(m, keys, head, curve, metrics))
        w.tissue_job = job
        tab.set_busy(True, "Starting…")
        tab.show_curve({})
        job.start()

    def _detector_trained(self, m, slides, head, curve, metrics):
        w, tab = self.w, self.w.tools.ai
        w.tissue_job = None
        m.update(head=head, slides=slides, trained=True, stale=False, metrics=metrics, curve=curve,
                 trained_at=time.time())
        if w.model_store is not None:
            w.model_store.save(m)
        plain = metrics.get("plain")
        kept = bool(head.get("plain"))
        how = ("Found the most cells" if "score" in curve and curve.get("checkpoint") else
               "Lowest validation loss" if curve.get("checkpoint") else "The last one")
        text = "Kept InstanSeg: training found no more cells" if kept else f"Saved epoch {metrics['saved_epoch']:,}"
        tip = f"{'No epoch beat it' if kept else how}, from {metrics['dots']:,} dots, {tissue_model._dur(metrics['secs'])}"
        if not kept and plain and metrics["f1"] <= plain["f1"] + 0.005:
            text += ", no better than InstanSeg alone"
        if kept or text.endswith("alone"):
            tip += "\nCorrect more areas, then train again"
        odd, shapes = metrics.get("half_dotted", 0), metrics.get("shapes", 0)
        if odd:
            text += f". {odd} of {shapes} areas look partly dotted"
            tip += "\nPartly dotted: InstanSeg finds many nuclei there that have no dot"
        tab.set_busy(False, text, tip)
        tab.refresh_counts()
        w.notify(f"Trained '{m['name']}'")

    @staticmethod
    def detector_head(m):
        """A detector's trained part, or None: it runs as it comes."""
        return m.get("head") if m.get("trained") else None

    def layer_names(self):
        if self.w._store is None:
            return []
        self._sync()
        return tissue_model.layer_names(self.w._store, [self.slide_key(s) for s in self.library_slides()])

    def layer_catalog(self):
        """Every annotation layer of the library's slides: [(slide, [(layer id, name, color, shapes)])]."""
        if self.w._store is None:
            return []
        self._sync()
        slides = self.library_slides()
        by_key = {self.slide_key(s): s for s in slides}
        out = {}
        for key, lid, name, color, shapes in tissue_model.layer_catalog(self.w._store, list(by_key)):
            out.setdefault(key, []).append((int(lid), name, color, int(shapes)))
        return [(by_key[k], out[k]) for k in by_key if k in out]

    def label_summary(self, slides, class_layers):
        if self.w._store is None:
            return [[0.0] * len(class_layers) for _ in slides]
        self._sync()
        return tissue_model.label_summary(self.w._store, slides, [self.slide_key(s) for s in slides], class_layers)

    def delete_model(self, m):
        if self.w.model_store is not None:
            self.w.model_store.delete(m)

    def restore_model(self, m):
        if self.w.model_store is not None:
            self.w.model_store.restore(m)

    def record(self, label, undo, redo):
        self.w.history.push(label, undo, redo)

    def cancel(self):
        if self.w.tissue_job is not None:
            self.w.tissue_job.cancel()

    def finish_now(self):
        """Training: stop reading and fit on what is read."""
        job = self.w.tissue_job
        if job is not None and hasattr(job, "finish_now"):
            cancelling = job.finish_now()
            return bool(cancelling)
        return False

    def confirm(self, title, text, go):
        """Ask before a job that the memory free right now can't comfortably hold: True to go ahead.
        (Tests replace this.)"""
        from . import chrome
        return chrome.ask(self.w, title, text, go)

    def _area_regions(self, slides, links):
        """Combine independent library records pointing to the same underlying image."""
        grouped = {}
        for slide in slides:
            source = tissue_model.source_image(slide)
            geoms = tissue_model.class_regions(self.w._store, self.slide_key(slide), links)
            if source in grouped:
                first, existing = grouped[source]
                grouped[source] = first, [a.union(b) for a, b in zip(existing, geoms)]
            else:
                grouped[source] = slide, geoms
        return list(grouped.values())

    # ---- training
    def train(self, m, resume=False):
        """Train the model (from scratch), or with `resume` continue from where its last training stopped."""
        w, tab = self.w, self.w.tools.ai
        if w.tissue_job is not None or w._store is None:
            return
        if m.get("kind") == "phenotype":
            return self._train_phenotype(m, resume)
        if m.get("kind") == "cells":
            return self._train_detector(m)
        self._sync()
        links = tab._links
        slides = tab.training_slides()
        settings = m.copy()
        settings["slides"] = [self.slide_key(s) for s in slides]
        if m.get("val_mode") == "slides" and len({tissue_model.source_image(s) for s in slides}) < 2:
            if not self.confirm("No whole-slide validation", "Select two distinct labeled images or train "
                                "without validation.", "Train without validation"):
                return
            settings["val_mode"] = "off"
        items = [(s, geoms) for s, geoms in self._area_regions(slides, links) if any(not g.is_empty for g in geoms)]
        for s, _ in items:
            s.open()
        if settings.get("val_mode") == "slides":
            settings["_held_out"] = tissue_model.whole_slide_holdout(
                [[g.area for g in geoms] for _, geoms in items], settings.get("val_share", 20) / 100)
            if not settings["_held_out"]:
                if not self.confirm("No whole-slide validation",
                                    "No held-out image leaves all classes represented in training.",
                                    "Train without validation"):
                    return
                settings["val_mode"] = "off"
        # what it will read (a sample of the labeled areas) and whether the memory free right now cuts it short
        plan = tissue_model.training_plan(settings, items)
        if plan["cut"]:
            free = resources.memory()[1]
            if not self.confirm("Not much memory free", (
                    f"Only {resources.size_text(free)} free: training would use fewer labels.\n\nTrain anyway?"),
                    "Train anyway"):
                return
        cache = self._read[1] if (resume and self._read and self._read[0] == m.get("id")) else None
        job = tissue_model.TrainJob(settings, items, plan, resume=resume, cache=cache)
        sessionlog.log("job", f"training '{m['name']}' ({m.get('kind')}) "
                              f"{('continued from the tiles read' if cache else 'continued') if job.resume else 'started'}"
                              f": classes "
                              f"{[c['name'] for c in m['classes']]}, {m.get('mpp')} µm/px, slides "
                              f"{[s.name for s, _g in items]}, plan {len(plan['units'])} tiles, "
                              f"{resources.size_text(plan['bytes'])} kept of {resources.size_text(plan['room'])}"
                              f"{', cut short' if plan['cut'] else ''}")
        job.progress.connect(tab.set_progress)
        job.stage.connect(tab.set_stage)
        job.curve.connect(tab.show_curve)
        job.snapshot.connect(self._snapshot)
        self._job_head = None
        job.finished.connect(lambda r, m=m: self._trained(m, r))
        job.failed.connect(self._failed)
        w.tissue_job = job
        tab.set_busy(True, "Starting…")
        tab.curve.set_curve(m.get("curve") if job.resume else {})
        job.set_live(w.viewer.tuning_visible)
        job.start()
        self.preview_refresh()                      # (if it is open; training never opens it: it locks the zoom)

    def _trained(self, m, r):
        w, tab = self.w, self.w.tools.ai
        job, w.tissue_job = w.tissue_job, None
        if job is not None:
            m["slides"] = job.model.get("slides", [])
        sessionlog.log("job", f"training '{m['name']}' finished in {r['secs']:.1f} s on the {r['device']}: "
                              f"held-out accuracy {r['metrics'].get('accuracy')!s} "
                              f"({r['metrics'].get('validated_on', '')})")
        m.update(head=r["head"], metrics=r["metrics"], curve=r["curve"], trained=True, stale=False,
                 trained_at=time.time())
        # what it read, kept (one model at a time) so Continue carries on from there instead of reading it again
        self._read = (m.get("id"), r["cache"]) if r.get("cache") else None
        self._job_head = None
        QTimer.singleShot(0, self.preview_refresh)
        if w.model_store is not None:
            w.model_store.save(m)
        met = r["metrics"]
        what = (f"{met['crops']['train']:,} labeled crops" if "crops" in met else
                f"{met.get('cells', {}).get('train', 0):,} labeled cells")
        tab.set_busy(False, f"Trained {tissue_model._dur(r['secs'])}",
                     f"On the {r['device']}, from {what}. Not converged? Continue training")
        tab._rebuild()
        w.notify(f"Trained '{m['name']}'")

    # ---- a ready-made nucleus detector
    @staticmethod
    def detector_model(key=nuclei.DEFAULT):
        """The built-in detector as a model, with the detail and least distance last chosen."""
        from . import dialogs
        st, best = dialogs.settings(), nuclei.BY_KEY[key]["mpp"]
        fine = str(st.value("nuclei/detail", "Standard")) == "Fine"
        try:
            dist = min(nuclei.MIN_DIST_MAX, max(0.0, float(st.value("nuclei/min_dist", 0) or 0)))
        except (TypeError, ValueError):
            dist = 0.0
        return {"kind": "cells", "name": nuclei.BY_KEY[key]["name"], "detector": key, "builtin": True,
                "mpp": nuclei.USER_MPP if fine else best, "min_dist": dist}

    @staticmethod
    def keep_detector_settings(m):
        from . import dialogs
        st = dialogs.settings()
        st.setValue("nuclei/detail", next((n for n, v in nuclei.DETAILS if v == m.get("mpp")), "Standard"))
        st.setValue("nuclei/min_dist", float(m.get("min_dist") or 0))

    def ask_find_nuclei(self, slides):
        """Analyze… > Find nuclei: where and how, then the run (one queued job per slide)."""
        w, slides = self.w, list(slides)
        if not slides:
            w.notify("Select slides first", 2500)
            return
        from .pickers import FindNucleiDialog
        m = w.tools.ai.builtin
        here = len(slides) == 1 and slides[0] is w.active
        dlg = FindNucleiDialog(slides, m, self.run_layers() if here else None, w)
        if not dlg.exec():
            return
        scope, mpp, dist = dlg.values()
        m.update(mpp=mpp, min_dist=dist)
        self.keep_detector_settings(m)
        w.tools.ai.show_detector_settings()
        if scope == "view":
            self.run_field_of_view(m)
        elif scope.startswith("layer:"):
            self.run_layer(m, scope[6:])
        else:
            self.run(m, slides)

    def find_tissue(self, slides):
        """Find tissue (by its color, no model) on `slides`, one queued job each; the results are area runs."""
        for s in slides:
            self._queue_run("tissue", "Find tissue", s, lambda s=s: self._launch_tissue(s), analyze.TISSUE)

    def _launch_tissue(self, s):
        w, tab = self.w, self.w.tools.ai
        s.open()
        job = analyze.TissueJob(s)
        rec = runs.base_record(s)
        rec.update(method="color", classes=analyze.TISSUE["classes"], mpp=analyze.TISSUE["mpp"])
        job.run_id = w.run_store.start(w._cell_key(s), "area", "Tissue", rec)["id"] if w.run_store else None
        job.progress.connect(tab.set_progress)
        job.finished.connect(self._tissue_found)
        job.failed.connect(self._failed)
        w.tissue_job = job
        tab.set_busy(True, f"Finding tissue on {s.name}…", run=True, model=analyze.TISSUE)
        return job

    def _tissue_found(self, r):
        w, tab = self.w, self.w.tools.ai
        job, w.tissue_job = w.tissue_job, None
        s, rid = r["slide"], getattr(job, "run_id", None)
        self._save_result(s, analyze.TISSUE, r, rid)
        tab.set_busy(False)
        area = f", {r['summary']['total'] / 1e6:,.1f} mm²" if s.mpp else ""
        sessionlog.log("job", f"run {rid}: found tissue on {s.name}{area} in {r['secs']:.1f} s")
        if s is w.active:
            w.overlay_buttons["tissue"].setChecked(True)
            w.show_run(s, rid) if rid is not None else w._show_result(s)
        w.notify(f"Tissue found on {s.name}{area}. See the Review tab", 4000)

    def _find_nuclei(self, m, slides=None, region=None):
        """Every nucleus in the open slide's tissue (or `slides`', one job each), through the job queue; each slide's
        nuclei become unassigned editable dots and a saved analysis run."""
        w = self.w
        slides = list(slides) if slides else ([w.active] if w.active is not None else [])
        if not slides:
            w.notify("Open a slide first", 2500)
            return
        key = m.get("detector") or nuclei.DEFAULT
        if nuclei.available(key) is None:
            w.notify(f"{nuclei.BY_KEY[key]['name']} isn't on this computer", 4000)
            return
        if m.get("builtin"):
            m = dict(m)                                  # (as set now, even if the job waits)
        name = m["name"] if self.detector_head(m) else nuclei.BY_KEY[key]["name"]
        for s in slides:
            self._queue_run("nuclei", f"Find nuclei ({name})", s,
                            lambda s=s: self._launch_nuclei(m, s, key, region), m, region)

    def _launch_nuclei(self, m, s, key, region=None):
        """Its turn in the queue: the nucleus job, ready to start."""
        w, tab = self.w, self.w.tools.ai
        dist = float(m.get("min_dist") or 0)
        d, head = nuclei.BY_KEY[key], self.detector_head(m)
        name = m["name"] if head else d["name"]
        mpp = nuclei.model_mpp(m)
        job = nuclei.NucleiJob(key, s, region, dist, head, name, mpp)
        job.model = m
        rec = runs.base_record(s, region)
        rec.update(detector={"key": key, "name": d["name"], "long": d.get("long"), "licence": d.get("licence"),
                             "mpp": mpp, "min_dist": dist}, mpp=mpp, model={"id": m.get("id"), "name": m.get("name")})
        if head:
            rec["detector"]["trained"] = {"name": name, "version": nuclei.head_version(head),
                                          "dots": (m.get("metrics") or {}).get("dots")}
        job.run_id = w.run_store.start(w._cell_key(s), "nuclei", name, rec)["id"] if w.run_store else None
        job.progress.connect(tab.set_progress)
        job.finished.connect(lambda r, m=m: self._found_nuclei(m, r))
        job.failed.connect(self._failed)
        w.tissue_job = job
        tab.set_busy(True, f"Finding nuclei on {s.name}…", run=True, model=m)
        sessionlog.log("job", f"finding nuclei with {name} on {s.name} started")
        return job

    def _found_nuclei(self, m, r):
        """Record the detected nuclei so they can be viewed and painted in Label."""
        w, tab = self.w, self.w.tools.ai
        job, w.tissue_job = w.tissue_job, None
        s, n = r["slide"], len(r["x"])
        d = nuclei.BY_KEY[r["detector"]]
        region = r.get("region")
        if region is not None:
            tissue = float(region[2] * region[3]) * (s.mpp or 1.0) ** 2
        else:
            try:
                mask, mask_px, _norm = nuclei.slide_info(s)
                tissue = float(np.count_nonzero(mask)) * (mask_px * (s.mpp or 1.0)) ** 2
            except Exception:
                tissue = 0.0
        x, y, score = r["x"], r["y"], r["score"]
        if isinstance(region, runs.LayerArea):
            keep = region.inside(x, y)
            x, y, score, n = x[keep], y[keep], score[keep], int(keep.sum())
            tissue = float(region.shape.area) * (s.mpp or 1.0) ** 2
        summary, objs = runs.nuclei_stats(x, y, np.clip(score, 0, 1), s.mpp, tissue)
        rid = getattr(job, "run_id", None)
        added = w.add_detected_cells(s, objs["cx"], objs["cy"], objs["score"], rid)
        if rid is not None:
            w.run_store.finish(rid, summary, objs, None,
                               record={"device": r["device"], "secs": r["secs"], "editable_nuclei": True})
            w._shown_run[id(s)] = rid
        sessionlog.log("job", f"run {rid}: found {n:,} nuclei with {job.name} on {s.name} in {r['secs']:.1f} s "
                              f"on the {r['device']}")
        sessionlog.log("job", f"run {rid} steps: {r['steps']}")
        tab.set_busy(False)
        note = f"{added:,} dots as a new class in Label > Cells" if added else "No dots added"
        tab.say(f"Run {rid}: {n:,} nuclei in {r['secs']:.0f} s", f"{s.name}, {r['device']}, {note}", model=m)
        if s is w.active:
            w._show_result(s)
            if added:
                w.overlay_buttons["detections"].setChecked(True)
        w.notify(f"Found {n:,} nuclei, {note}", 4500)

    def _failed(self, message):
        w, tab = self.w, self.w.tools.ai
        job, w.tissue_job = w.tissue_job, None
        rid = getattr(job, "run_id", None)
        if rid is not None and w.run_store is not None:
            w.run_store.fail(rid, message, cancelled=message == "Canceled")
        self._job_head = None
        QTimer.singleShot(0, self.preview_refresh)
        sessionlog.log("job", f"AI job stopped: {message}")
        tab.set_busy(False, "Stopped." if message == "Canceled" else f"Couldn't finish: {message}")
        tab.curve.set_curve((tab.model or {}).get("curve"))

    def _nucleus_source(self, slide, region=None, model=None):
        """Choose a detection run that covers the requested region, or the whole slide, made at the detail the
        phenotyper `model` asks for."""
        mpp = float((model or {}).get("nucleus_mpp") or nuclei.BY_KEY[nuclei.DEFAULT]["mpp"])
        w = self.w
        if w.run_store is None:
            return None
        for run in w.run_store.for_slide(w._cell_key(slide)):
            if run["kind"] != "nuclei" or run["record"].get("layer"):     # (a layer's run covers only its shapes)
                continue
            if abs(float(run["record"].get("mpp") or nuclei.BY_KEY[nuclei.DEFAULT]["mpp"]) - mpp) > 1e-6:
                continue
            bounds = run["record"].get("region")
            if bounds is None:
                return run
            if region is not None:
                x, y, width, height = bounds
                x0, y0, w0, h0 = region
                if x <= x0 and y <= y0 and x0 + w0 <= x + width and y0 + h0 <= y + height:
                    return run
        return None

    def _phenotype_input(self, slide, region, model=None):
        """The nuclei a phenotype run works on: (points, run id, what they are). A saved detection that
        covers the area, else None for all three but the text: they are found as part of the run."""
        source = self._nucleus_source(slide, region, model)
        points = self.w.run_store.objects(source["id"]) if source is not None else None
        if points is not None:
            return points, source["id"], f"Saved detection (Run {source['id']})"
        return None, None, "Fresh nucleus detection"

    def describe_nucleus_input(self, slide, region, model=None):
        """A line for the Run section: where the nuclei come from."""
        source = self._nucleus_source(slide, region, model)
        if source is None:
            return "Fresh nucleus detection"
        desc = f"Saved detection (Run {source['id']})"
        bounds = source["record"].get("region")
        by_class = (source.get("summary") or {}).get("classes") or ()
        if by_class and (region is None or (bounds is not None and tuple(bounds) == tuple(region))):
            desc += f", {sum(x.get('count', 0) for x in by_class):,} dots"
        return desc

    def _launch_phenotype(self, model, slide, region=None):
        w, tab = self.w, self.w.tools.ai
        slide.open()
        points, source_id, description = self._phenotype_input(slide, region, model)
        job = PhenotypeRunJob(model, slide, points, region)
        record = runs.base_record(slide, region)
        metrics = model.get("metrics") or {}
        record.update(mpp=phenotype.MPP, classes=model["classes"],
                      source_nuclei_run=source_id, nucleus_source=description,
                      source_point_count=len(points["cx"]) if points is not None else None,
                      detector=description if points is not None else
                      f"InstanSeg at {model.get('nucleus_mpp') or nuclei.BY_KEY[nuclei.DEFAULT]['mpp']:g} µm/px")
        cut = phenotype.cutoff_of(model)
        record.update(cutoff={"class": model["classes"][cut[0]]["name"], "at": round(cut[1] * 100)} if cut else None,
                      model={"id": model["id"], "name": model["name"], "kind": "phenotype",
                             "type": "Cell phenotyping", "encoder": model["encoder"],
                             "version": tissue_model.model_version(model), "trained_at": model.get("trained_at"),
                             "accuracy": metrics.get("accuracy"), "validated_on": metrics.get("validated_on")})
        job.run_id = w.run_store.start(w._cell_key(slide), "phenotype", model["name"], record)["id"] if w.run_store else None
        job.progress.connect(tab.set_progress)
        job.failed.connect(self._failed)
        job.finished.connect(self._phenotype_ran)
        w.tissue_job = job
        sessionlog.log("job", f"run {job.run_id}: running '{model['name']}' on {slide.name} started ({description})")
        tab.set_busy(True, f"Classifying nuclei on {slide.name}…", run=True, model=model)
        return job

    def _phenotype_ran(self, result):
        w, tab = self.w, self.w.tools.ai
        job, w.tissue_job = w.tissue_job, None
        rid, slide = job.run_id, result["slide"]
        sessionlog.log("job", f"run {rid}: running '{job.model['name']}' on {slide.name} finished in "
                              f"{result['secs']:.1f} s on the {result['device']}: "
                              f"{result['summary']['total']:,} nuclei classified")
        sessionlog.log("job", f"run {rid} steps: {result['steps']}")
        if rid is not None:
            w.run_store.finish(rid, result["summary"], result["objects"], None,
                               record={"device": result["device"], "secs": result["secs"],
                                        "source_point_count": result["summary"]["total"]})
            w._shown_run[id(slide)] = rid
        tab.set_busy(False)
        tab.say(f"Run {rid}: {result['summary']['total']:,} nuclei classified", model=job.model)
        if slide is w.active:
            if w.viewer.cells_shown:
                w.overlay_buttons["detections"].setChecked(False)
            w.overlay_buttons["tissue"].setChecked(True)
            if rid is not None:
                w.show_run(slide, rid)
            else:
                w._show_result(slide)
        w.notify(f"Run {rid} ready. See the Review tab", 4000)

    # ---- running
    def view_region(self):
        """The level-zero bounds of the viewport intersected with the slide."""
        w = self.w
        slide, viewer = w.active, w.viewer
        if slide is None:
            return
        rect = viewer.mapToScene(viewer.viewport().rect()).boundingRect()
        x0, y0 = max(0, int(np.floor(rect.left()))), max(0, int(np.floor(rect.top())))
        x1, y1 = min(slide.width, int(np.ceil(rect.right()))), min(slide.height, int(np.ceil(rect.bottom())))
        if x1 > x0 and y1 > y0:
            return x0, y0, x1 - x0, y1 - y0

    def run_layers(self):
        """The open slide's annotation layers that have shapes (where a run can be limited to), by name."""
        w = self.w
        if getattr(w, "active", None) is None:     # (asked while the window is still being built)
            return []
        return [l.name for l in w.annotation_doc(w.active).layers if l.annos]

    def layer_area(self, name):
        """runs.LayerArea of the open slide's layer of that name, or None when it has no area on the slide."""
        w = self.w
        slide = w.active
        if slide is None:
            return None
        layer = next((l for l in w.annotation_doc(slide).layers if l.name == name and l.annos), None)
        if layer is None:
            return None
        shape = layer.region()
        if shape.is_empty:
            return None
        x0, y0, x1, y1 = shape.bounds
        x0, y0 = max(0, int(np.floor(x0))), max(0, int(np.floor(y0)))
        x1, y1 = min(slide.width, int(np.ceil(x1))), min(slide.height, int(np.ceil(y1)))
        return runs.LayerArea((x0, y0, x1 - x0, y1 - y0), shape, name) if x1 > x0 and y1 > y0 else None

    def run_layer(self, m, name):
        """Run `m` inside a layer's shapes, as they are now, even if the job will wait."""
        area = self.layer_area(name)
        if area is None:
            self.w.notify(f"'{name}' has no area on this slide", 3500)
            return
        self.run(m, [self.w.active], region=area)

    def run_field_of_view(self, m, annotate=False):
        """Capture the visible slide rectangle now, even if the job will wait. `annotate`: once the run is queued, draw
        that rectangle on the slide's active layer."""
        region = self.view_region()
        if region is None:
            self.w.notify("The current view is outside the slide.", 3500)
            return
        slide, before = self.w.active, self._queued
        self.run(m, [slide], region=region)
        if annotate and self._queued > before:
            x0, y0, width, height = region
            self.w.annotation_doc(slide).add(rectangle(x0, y0, x0 + width, y0 + height), "rectangle")

    def run(self, m, slides=None, region=None):
        """Run model `m` on the open slide (or on `slides`, one job each), through the job queue."""
        w = self.w
        if m.get("kind") == "cells":
            return self._find_nuclei(m, slides, region)
        slides = list(slides) if slides else ([w.active] if w.active is not None else [])
        if not slides:
            w.notify("Open a slide first", 2500)
            return
        if m.get("kind") == "phenotype":
            if not m.get("trained") or m.get("head") is None:
                w.notify("Train the phenotyper first", 2500)
                return
            snapshot = dict(m, classes=[dict(c) for c in m["classes"]])
            for s in slides:
                self._queue_run("run", f"Phenotype nuclei with '{m['name']}'", s,
                                lambda s=s: self._launch_phenotype(snapshot, s, region), m, region)
            return
        need = 0
        for s in slides:
            try:
                s.open()
                need = max(need, tissue_model.run_bytes(m, s, region))
            except Exception:
                pass
        free = resources.memory()[1]
        if need > free * 0.6 and not self.confirm("Not much memory free", (
                f"Needs about {resources.size_text(need)}, {resources.size_text(free)} free.\n\nRun anyway?"),
                "Run anyway"):
            return
        for s in slides:
            self._queue_run("run", f"Run '{m['name']}'", s, lambda s=s: self._launch_run(m, s, region), m, region)

    def _queue_run(self, kind, title, s, launch, m=None, region=None):
        """A model run or nucleus search on slide s, queued (jobs.py). It waits while a model trains: they share
        the Train tab's progress bar and Stop."""
        w = self.w
        self._queued += 1
        spec = {"how": kind, "model": m.get("id"), "slides": [w._cell_key(s)]} if m is not None else None
        if spec is not None and kind == "nuclei":
            spec["detector"] = m.get("detector") or nuclei.DEFAULT
            spec["min_dist"] = float(m.get("min_dist") or 0)
            spec["mpp"] = nuclei.model_mpp(m)
        if spec is not None and region is not None:
            spec["region"] = list(region)
        if isinstance(region, runs.LayerArea):
            target = f"layer '{region.layer}' on {s.name}"
            if spec is not None:
                spec.update(layer=region.layer, shape=region.shape.wkt)
        else:
            target = f"field of view on {s.name}" if region is not None else s.name
        w.queue_job(kind, f"{title} on {target}", [s], launch, ready=lambda: w.tissue_job is None,
                    wait_text="Waiting for training to end", open_result=lambda j, s=s: self._open_run(s, j),
                    spec=spec)

    def _open_run(self, s, j):
        """A finished run's result: its slide, showing it."""
        w = self.w
        rid = getattr(j.worker, "run_id", None)
        w.open_slide(s)
        if rid is not None:
            w.show_run(s, rid)
            w.tools.tabs.setCurrentWidget(w.tools.results)

    def _launch_run(self, m, s, region=None):
        """Its turn in the queue: the run, ready to start."""
        w, tab = self.w, self.w.tools.ai
        s.open()
        need, free = tissue_model.run_bytes(m, s, region), resources.memory()[1]
        job = tissue_model.RunJob(m, s, region)
        rec = runs.base_record(s, region)
        met = m.get("metrics") or {}
        rec.update(model={"id": m.get("id"), "name": m["name"], "kind": m.get("kind"),
                          "type": dict((t[0], t[1]) for t in tissue_model.TYPES).get(m.get("kind"), m.get("kind")),
                          "version": tissue_model.model_version(m), "trained_at": m.get("trained_at"),
                          "accuracy": met.get("accuracy"), "validated_on": met.get("validated_on"),
                          "encoder": m.get("encoder"), "trained_on": len(m.get("slides") or [])},
                   classes=[{"name": c["name"], "color": c["color"]} for c in m["classes"]],
                   mpp=float(m["mpp"]), min_area=float(m.get("min_area") or 0))
        job.run_id = w.run_store.start(w._cell_key(s), "area", m["name"], rec)["id"] if w.run_store else None
        sessionlog.log("job", f"run {job.run_id}: running '{m['name']}' on {s.name} started (about {resources.size_text(need)} "
                              f"of memory needed, {resources.size_text(free)} free)")
        job.progress.connect(tab.set_progress)
        job.finished.connect(lambda r, m=m: self._ran(m, r))
        job.failed.connect(self._failed)
        w.tissue_job = job
        tab.set_busy(True, f"Classifying {s.name}…", run=True, model=m)
        return job

    def _ran(self, m, r):
        w, tab = self.w, self.w.tools.ai
        job, w.tissue_job = w.tissue_job, None
        s = r["slide"]
        rid = getattr(job, "run_id", None)
        sessionlog.log("job", f"run {rid}: running '{m['name']}' on {s.name} finished in {r['secs']:.1f} s on the "
                              f"{r['device']}")
        sessionlog.log("job", f"run {rid} steps: {r['steps']}")
        parts = self._save_result(s, m, r, rid)
        tab.set_busy(False)
        a = float(m.get("min_area") or 0)
        tab.say(f"Run {rid}: {parts}", f"{s.name}, {r['secs']:.1f} s on the {r['device']}" +
                (f"; pieces up to {a:,.0f} µm² removed" if a else "") + ". See the Review tab", model=m)
        w.overlay_buttons["tissue"].setChecked(True)
        if s is w.active:
            w.show_run(s, rid) if rid is not None else w._show_result(s)
        w.notify(f"Run {rid} ready. See the Review tab", 4000)

    def _save_result(self, s, m, r, rid):
        """A model's class map on a slide saved as run `rid`'s result (fixed from then on), with its summary and
        objects; returns each class's share, as text."""
        w = self.w
        cells, px = r["cells"], r["px"]
        img = tissue_model.map_image(cells, m["classes"])
        origin = r.get("origin", (0, 0))
        params = {"name": m["name"], "model_id": m["id"], "classes": m["classes"], "origin": origin,
                  "min_area": float(m.get("min_area") or 0), "run": rid}
        mid = (w.feature_store.add_map(w._cell_key(s), None, img, px, params, labels=cells)
               if w.feature_store is not None else None)
        if rid is not None:
            w.run_store.finish(rid, r.get("summary"), r.get("objects"), mid,
                               record={"device": r["device"], "secs": r["secs"], "map_px": px})
            w._overlays[rid] = {"image": img, "px": px, "name": m["name"], "profile_id": None,
                                "params": params, "labels": cells, "run": rid, "origin": origin}
            w._shown_run[id(s)] = rid
        nc = len(m["classes"])
        counts = np.bincount(cells.ravel(), minlength=nc)[:nc]
        shares = counts / max(1, counts.sum())                       # of what was classified
        return ", ".join(f"{c['name']} {f * 100:.0f}%" for c, f in zip(m["classes"], shares))

    # ---- the minimum piece size changed: the Live Preview shows it (results already made stay as they were)
    def min_area_changed(self, m):
        self._min_area_timer.start()
