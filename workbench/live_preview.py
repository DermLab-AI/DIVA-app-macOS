"""Live Preview for AI models: the Train tab's model run on the part of the slide under the Live Preview box, redrawn
whenever the model changes (each refit while an area classifier trains, each network snapshot while an area
segmentation model trains, a model opened or trained) and when the box moves to new tissue.

Always at the model's own resolution and with the same code as running it on the whole slide (features from
tissue_model), so what the box shows is what a full run would give there. Two stages, the first kept:
1. the box's area (plus a margin, so small pans and zooms reuse it) read at the model's resolution and encoded once:
   the area classifier's 104 features per 4 x 4 px cell, or area segmentation's three feature maps and the pixels;
2. the model on those features (well under a second): its class per cell / pixel, drawn in the class colors.
A newer request replaces an older one still waiting; stage 1 checks between tiles whether it is still wanted.
Larger than LIMIT model px a side (zoomed far out): nothing is computed, and the box says to zoom in."""
import threading
import time

import cv2
import numpy as np
from PySide6.QtCore import QObject, QRectF, Signal
from PySide6.QtGui import QColor, QImage

from . import features, nuclei, phenotype, resources, sessionlog, tissue_model as tm

LIMIT = 2304                  # model px: the most the box's area (with its margin) may span; beyond: "zoom in"
UNSURE = 0.75                 # "Shade unsure areas": cells whose likeliest class has less than this chance
PAD = 0.25                    # each side of the box's area is widened by this share, so small moves reuse stage 1
ALPHA = 120                   # the classes' colors over the slide in the box (0-255)
BOX_PX = 512                  # screen px: the box's side while it previews a model (fits the viewer when smaller)
from .viewer import TUNE_PX as TUNE_DEFAULT  # noqa: E402  (its side otherwise)


class PreviewEngine(QObject):
    """Computes the preview on its own thread. `ready` carries {"image": QImage, "rect": QRectF (scene / level-0
    px it covers), "note": str}; `note` alone ({"image": None, ...}) for a message instead of a picture."""
    ready = Signal(object)

    def __init__(self):
        super().__init__()
        self._cv = threading.Condition()
        self._want = None             # {"slide", "rect", "model"} the newest request
        self._head = None             # the model's trained part to apply: quick head dict / {"decoder": bytes}
        self._head_gen = 0
        self._gen = 0                 # bumps with every request
        self._cache = None            # (key, region (x, y, w, h) level-0, features)
        self._dec = (None, None)      # (head generation, ONNX session) of a deep snapshot
        self._phen = (None, None)    # (head generation, phenotyper)
        self._phen_predictions = None
        self._stop = False
        self._shown, self._failed, self._asked = [], 0, None     # this opening, for the log: seconds per picture, ...
        self.thread = threading.Thread(target=self._loop, name="live-preview", daemon=True)
        self.thread.start()

    # ---- requests (interface thread)
    def request(self, slide, rect, model, head=None):
        """Preview `model` (its "kind", "mpp", "classes") on the slide under `rect` (QRectF, level-0 px). `head`:
        the trained part to use (None: keep the one set last)."""
        with self._cv:
            if self._asked is None:
                self._asked = time.monotonic()
            if head is not None:
                self._head, self._head_gen = head, self._head_gen + 1
            self._want = {"slide": slide, "rect": QRectF(rect), "model": dict(model)}
            self._gen += 1
            self._cv.notify()

    def set_head(self, head, checkpoint=None):
        """A newer version of the model (a refit, a snapshot): redraw with it, same area."""
        with self._cv:
            self._head, self._head_gen = head, self._head_gen + 1
            if self._want is not None:
                if checkpoint is not None:
                    self._want = dict(self._want, model=dict(self._want["model"], checkpoint=checkpoint))
                self._cv.notify()

    def clear(self):
        with self._cv:
            self._want, self._head = None, None
            self._gen += 1
            shown, failed, asked = self._shown, self._failed, self._asked
            self._shown, self._failed, self._asked = [], 0, None
        if asked is not None:
            sessionlog.log("preview", f"closed after {time.monotonic() - asked:.0f} s: drawn {len(shown)}x"
                           + (f", typically {sorted(shown)[len(shown) // 2]:.2f} s, slowest {max(shown):.2f} s"
                              if shown else "") + (f", failed {failed}x" if failed else ""))

    def shutdown(self):
        with self._cv:
            self._stop = True
            self._cv.notify()

    # ---- the thread
    def _loop(self):
        done = (-1, -1)
        while True:
            with self._cv:
                while not self._stop and ((self._gen, self._head_gen) == done or self._want is None or self._head is None):
                    self._cv.wait(0.5)
                if self._stop:
                    return
                gen, want, head, hgen = self._gen, self._want, self._head, self._head_gen
            done = gen, hgen
            t0 = time.monotonic()
            try:
                out = self._compute(want, head, hgen, gen)
            except Exception as e:                       # never let the preview take DIVA down: say why
                sessionlog.error(f"Live Preview: {type(e).__name__}: {e}",
                                 (type(e), e, e.__traceback__))
                out = {"image": None, "rect": QRectF(), "note": "Preview failed (see the session log)"}
                self._failed += 1
            secs = time.monotonic() - t0
            if secs >= 1.0 and want["model"].get("kind") == "phenotype":
                sessionlog.log("preview", f"Cell phenotyping preview took {secs:.2f} s"
                                          + (" (superseded)" if gen != self._gen else ""))
            if out is not None and gen == self._gen:
                if out.get("image") is not None:
                    self._shown.append(secs)
                    if len(self._shown) == 1 and self._asked is not None:
                        sessionlog.log("preview", f"first picture {time.monotonic() - self._asked:.1f} s after asking")
                out["checkpoint"] = want["model"].get("checkpoint")
                self.ready.emit(out)

    def _stale(self, gen):
        return gen != self._gen

    def _compute(self, want, head, hgen, gen):
        slide, rect, model = want["slide"], want["rect"], want["model"]
        mpp = float(model["mpp"])
        slide.open()
        if model.get("kind") == "cells":
            return self._nuclei(slide, rect, head["detector"], gen, head.get("min_dist") or 0, head.get("head"), head.get("mpp"))
        if model.get("kind") == "phenotype":
            return self._phenotypes(slide, rect, model, head, hgen, gen)
        deep = model.get("kind") == "deep"
        ds, cell = tm._cell_px(slide, mpp)
        unit = ds * (16 if deep else tm.STRIDE)          # level-0 px of the result's grid step
        span_w, span_h = rect.width() * (1 + 2 * PAD) / ds, rect.height() * (1 + 2 * PAD) / ds
        if max(span_w, span_h) > LIMIT:
            return {"image": None, "rect": QRectF(), "note": "Zoom in to preview"}
        key = (id(slide), mpp, deep)
        c = self._cache
        if c is None or c[0] != key or not _inside(rect, c[1]):
            x0 = np.floor((rect.left() - rect.width() * PAD) / unit) * unit
            y0 = np.floor((rect.top() - rect.height() * PAD) / unit) * unit
            x1 = np.ceil((rect.right() + rect.width() * PAD) / unit) * unit
            y1 = np.ceil((rect.bottom() + rect.height() * PAD) / unit) * unit
            x0, y0 = max(0.0, x0), max(0.0, y0)
            x1, y1 = min(x1, np.ceil(slide.width / unit) * unit), min(y1, np.ceil(slide.height / unit) * unit)
            if x1 <= x0 or y1 <= y0:
                return {"image": None, "rect": QRectF(), "note": "Outside the slide"}
            region = (float(x0), float(y0), float(x1 - x0), float(y1 - y0))
            feats = self._features(slide, region, mpp, ds, deep, gen)
            if feats is None:                            # superseded while reading
                return None
            self._cache = c = (key, region, feats)
        region, feats = c[1], c[2]
        if self._stale(gen):
            return None
        t0 = time.perf_counter()
        lab, conf = self._decide(feats, head, hgen, deep)
        # the model's minimum piece size, as a full run applies it (pieces cut by the region's edge can't be
        # measured whole here; the spare margin around the box mostly covers that)
        lab = tm.remove_small(lab, tm.piece_cells(model.get("min_area"), ds if deep else ds * tm.STRIDE, slide.mpp))
        img = tm.map_image(lab, model["classes"])
        img[..., 3] = np.where(img[..., 3] > 0, ALPHA, 0)
        note = ""
        if model.get("unsure"):                         # where it can't decide: white, to label there next
            low = conf < UNSURE
            img[low] = (255, 255, 255, 190)
            note = f"unsure {low.mean() * 100:.0f}%"
        q = QImage(np.ascontiguousarray(img).data, img.shape[1], img.shape[0], img.shape[1] * 4,
                   QImage.Format_RGBA8888).copy()
        return {"image": q, "rect": QRectF(*region), "note": note, "secs": time.perf_counter() - t0}

    def _nuclei(self, slide, rect, key, gen, min_dist=0.0, trained=None, mpp=None):
        """A detector's nuclei under the box (with the margin, so small moves reuse them), drawn as dots. The least
        distance between them is applied after what is kept, so changing it doesn't detect again."""
        mpp = mpp or nuclei.BY_KEY[key]["mpp"]
        f = mpp / (slide.mpp or 0.5)                      # level-0 px per model px
        if max(rect.width(), rect.height()) * (1 + 2 * PAD) / f > LIMIT:
            return {"image": None, "rect": QRectF(), "note": "Zoom in to preview"}
        c, what = self._cache, (id(slide), "cells", key, nuclei.head_version(trained), mpp)
        if c is None or c[0] != what or not _inside(rect, c[1]):
            x0, y0 = max(0.0, rect.left() - rect.width() * PAD), max(0.0, rect.top() - rect.height() * PAD)
            x1 = min(float(slide.width), rect.right() + rect.width() * PAD)
            y1 = min(float(slide.height), rect.bottom() + rect.height() * PAD)
            if x1 <= x0 or y1 <= y0:
                return {"image": None, "rect": QRectF(), "note": "Outside the slide"}
            region = (x0, y0, x1 - x0, y1 - y0)
            if self._stale(gen):
                return None
            pts = nuclei.detect(slide, key, region, use_mask=False, head=trained, mpp=mpp)
            self._cache = c = (what, region, pts)
        (x0, y0, w, h), (xs, ys, score) = c[1], c[2]
        if min_dist:
            keep = nuclei.spread(xs, ys, score, min_dist / (slide.mpp or 0.5))
            xs, ys = xs[keep], ys[keep]
        W, H = max(1, int(round(w / f))), max(1, int(round(h / f)))
        img = np.zeros((H, W, 4), np.uint8)
        r = max(3, int(round(1.6 / mpp)))              # a dot about 3 µm across
        for px, py in zip(xs, ys):
            p = (int((px - x0) / f), int((py - y0) / f))
            cv2.circle(img, p, r + 2, (12, 13, 15, 235), 2, cv2.LINE_AA)
            cv2.circle(img, p, r + 2, (79, 195, 200, 255), 1, cv2.LINE_AA)
        inside = (xs >= rect.left()) & (xs < rect.right()) & (ys >= rect.top()) & (ys < rect.bottom())
        q = QImage(np.ascontiguousarray(img).data, W, H, W * 4, QImage.Format_RGBA8888).copy()
        return {"image": q, "rect": QRectF(x0, y0, w, h), "note": f"{int(inside.sum()):,} preview nuclei in the box"}

    def _phenotypes(self, slide, rect, model, head, hgen, gen):
        """Color the same nuclei a full phenotype run would classify."""
        read, scale = phenotype.slide_reader(slide)
        if max(rect.width(), rect.height()) * (1 + 2 * PAD) * scale > LIMIT:
            return {"image": None, "rect": QRectF(), "note": "Zoom in to preview"}
        key = (id(slide), "phenotype", model.get("nucleus_run"), model.get("nucleus_mpp"))
        cached = self._cache
        if cached is None or cached[0] != key or not _inside(rect, cached[1]):
            x0 = max(0.0, rect.left() - rect.width() * PAD)
            y0 = max(0.0, rect.top() - rect.height() * PAD)
            x1 = min(float(slide.width), rect.right() + rect.width() * PAD)
            y1 = min(float(slide.height), rect.bottom() + rect.height() * PAD)
            if x1 <= x0 or y1 <= y0:
                return {"image": None, "rect": QRectF(), "note": "Outside the slide"}
            region = x0, y0, x1 - x0, y1 - y0
            points = model.get("points")
            if points is None:
                xs, ys, _ = nuclei.detect(slide, nuclei.DEFAULT, region, use_mask=False, mpp=model.get("nucleus_mpp"))
            else:
                x, y = points["cx"], points["cy"]
                keep = (x >= x0) & (y >= y0) & (x < x1) & (y < y1)
                xs, ys = x[keep], y[keep]
            self._cache = cached = key, region, np.column_stack((xs, ys))
        _, (x0, y0, w, h), xy = cached
        if self._stale(gen):
            return None
        if self._phen[0] != hgen:
            self._phen = hgen, phenotype.Classifier.from_weights([c["name"] for c in model["classes"]], head)
        predicted = self._phen_predictions
        if predicted is None or predicted[0] != hgen or predicted[1] is not cached:
            try:
                prob = self._phen[1].predict(read, xy, scale, lambda: self._stale(gen))
            except InterruptedError:
                return None
            self._phen_predictions = (hgen, cached, prob)
        else:
            prob = predicted[2]
        labels, confidence = phenotype.call(prob, phenotype.cutoff_of(model))
        colors = [QColor(c["color"]).getRgb() for c in model["classes"]]
        W, H = max(1, round(w * scale)), max(1, round(h * scale))
        img = np.zeros((H, W, 4), np.uint8)
        r = max(2, round(1.6 / phenotype.MPP))
        for (x, y), k, conf in zip(xy, labels, confidence):
            p = int((x - x0) * scale), int((y - y0) * scale)
            color = (255, 255, 255, 255) if model.get("unsure") and conf < UNSURE else colors[k]
            cv2.circle(img, p, r + 2, (12, 13, 15, 235), 2, cv2.LINE_AA)
            cv2.circle(img, p, r + 2, color, 1, cv2.LINE_AA)
        q = QImage(img.data, W, H, W * 4, QImage.Format_RGBA8888).copy()
        return {"image": q, "rect": QRectF(x0, y0, w, h), "note": "" if len(xy) else "No nuclei here"}

    def _features(self, slide, region, mpp, ds, deep, gen):
        """Stage 1 for a region (level-0 x, y, w, h): quick: (features with a margin of cells, margin in cells,
        grid (rows, cols)); deep: (f4, f8, f16, x, margin px, (h, w) model px)."""
        x, y, w, h = region
        if deep:
            M = tm.CROP_MARGIN
            mw, mh = int(round(w / ds)), int(round(h / ds))
            mw, mh = -(-mw // 16) * 16, -(-mh // 16) * 16
            rgb = features.read_rgb(slide, x - M * ds, y - M * ds, (mw + 2 * M) * ds, (mh + 2 * M) * ds, mpp)
            if rgb.shape[:2] != (mh + 2 * M, mw + 2 * M):
                rgb = cv2.resize(rgb, (mw + 2 * M, mh + 2 * M), interpolation=cv2.INTER_AREA)
            if self._stale(gen):
                return None
            f4, f8, f16 = tm.encode_maps(rgb)
            xin = (rgb.transpose(2, 0, 1)[None] / 255.0).astype(np.float32)
            return (f4, f8, f16, xin, M, (mh, mw))
        m = tm.MARGIN * ds
        rgb = features.read_rgb(slide, x - m, y - m, w + 2 * m, h + 2 * m, mpp)
        if self._stale(gen):
            return None
        F = tm.encode(rgb)
        c = tm.MARGIN // tm.STRIDE
        return (F, c, (int(round(h / (ds * tm.STRIDE))), int(round(w / (ds * tm.STRIDE)))))

    def _decide(self, feats, head, hgen, deep):
        """Stage 2: the class of every cell (quick) or model pixel (deep) of the region."""
        if deep:
            f4, f8, f16, xin, M, (mh, mw) = feats
            if self._dec[0] != hgen:
                self._dec = (hgen, _session(head["decoder"]))
            logits = resources.gpu_run(self._dec[1], {"f4": f4, "f8": f8, "f16": f16, "x": xin})[0][0]
            z = logits[:, M:M + mh, M:M + mw]
            e = np.exp(z - z.max(0, keepdims=True))
            return z.argmax(0).astype(np.uint8), (e.max(0) / e.sum(0))
        F, c, (rows, cols) = feats
        P = tm.predict_proba(head, F)
        if tm.SMOOTH > 0:
            P = np.stack([cv2.GaussianBlur(P[..., k], (0, 0), tm.SMOOTH) for k in range(P.shape[-1])], -1)
        P = P[c:c + rows, c:c + cols]
        return P.argmax(-1).astype(np.uint8), P.max(-1)


def _inside(rect, region):
    x, y, w, h = region
    return rect.left() >= x - 1 and rect.top() >= y - 1 and rect.right() <= x + w + 1 and rect.bottom() <= y + h + 1


def _session(data):
    """An ONNX session for a decoder (bytes): DirectML when it works, else the processor."""
    ort = resources.onnxruntime()
    data = bytes(np.asarray(data, np.uint8)) if not isinstance(data, (bytes, bytearray)) else bytes(data)
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    opts.intra_op_num_threads = resources.cpu_threads()
    if "DmlExecutionProvider" in ort.get_available_providers():
        try:
            with resources.GPU_LOCK:                 # (made one at a time too)
                return ort.InferenceSession(data, opts, providers=[("DmlExecutionProvider",
                                                                     resources.dml_options())])
        except Exception as e:
            resources.gpu_failed("Live Preview's model", e)
    return ort.InferenceSession(data, opts, providers=["CPUExecutionProvider"])


def model_scale(slide, mpp):
    """The view's zoom (screen px per level-0 px) at which one screen pixel is one model pixel."""
    return (slide.mpp or 0.5) / max(float(mpp), slide.mpp or 0.5)
