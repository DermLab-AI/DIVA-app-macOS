"""The wand tool in the viewer: a stroke's thread, its previews, and its shape going into the layer.

WandTool is a mixin: SlideViewer inherits from it, so these methods use the viewer's own state (its
transform, tool sizes, annotations) as before. The wand's engine (what a brush stroke selects, and its
outline by matting) is wand.py; this is the part that runs it while you brush."""

import numpy as np
import shapely

from PySide6.QtCore import QPointF, QRectF
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPolygonF, QTransform

from . import annotations as anno, sessionlog, slides as wsi, theme
from .annotation_item import geom_path


_WARMED = []


def _wand_warm_up():
    """The wand's code (its matting maths compiled with Numba: about 2 s to load, about 5 s to compile the first time
    on a computer), loaded on a worker thread: at startup, while the window is being built (app.run), and again if
    needed when the wand is picked, so neither picking the wand nor the first stroke waits for it."""
    if _WARMED:
        return
    _WARMED.append(True)
    import threading

    def work():
        try:
            from . import matting, wand  # noqa: F401
            matting.warm_up()
        except Exception:
            pass
    threading.Thread(target=work, name="wand-warm-up", daemon=True).start()


SLOW_STROKE = 3.0              # s from letting go to the shape: a slow stroke (its detail logged, kept to replay)
REPLAYS_KEPT = 5


def save_replay(wd):
    """A finished stroke kept in logs/wand-replays (the newest REPLAYS_KEPT): the prepared view's picture, what was
    done (brush circles and choosiness, in order), the shape it grew or cut. tools/replay_wand.py runs it again
    with each step's time. Returns the file's path (None without a session log)."""
    import time
    if not sessionlog.started():
        return None
    src = wd["source"]
    d = sessionlog.folder() / "wand-replays"
    d.mkdir(parents=True, exist_ok=True)
    p = d / time.strftime("wand %Y-%m-%d %H%M%S.npz")
    ev = [e for e in wd.get("events", []) if e[0] in ("brush", "level")]
    kind = np.array([0 if e[0] == "brush" else 1 for e in ev], np.int8)
    a = np.array([e[1] for e in ev], np.float32)
    b = np.array([e[2] if e[0] == "brush" else 0 for e in ev], np.float32)
    extra = {}
    if wd.get("base0") is not None:
        extra["base"] = wd["base0"]
    if wd.get("clip") is not None:
        extra["clip"] = wd["clip"]
    np.savez_compressed(p, rgb=src["rgb"], valid=src["valid"] if src.get("valid") is not None else np.ones(0, bool),
                        radius=np.float32(src["r"]), dpr=np.float32(src["dpr"]), kind=kind, a=a, b=b,
                        subtract=np.bool_(wd.get("subtract", False)), **extra)
    for q in sorted(d.glob("wand *.npz"), key=lambda q: q.stat().st_mtime)[:-REPLAYS_KEPT]:
        try:
            q.unlink()
        except OSError:
            pass
    return p


class WandTool:
    """The wand's part of SlideViewer (see the module doc)."""

    @property
    def last_wand(self):
        """The last wand shape made or changed (an Annotation; the app sets it), or None."""
        v = getattr(self, "_wand_versions", None)
        return v[0] if v else None

    @last_wand.setter
    def last_wand(self, a):
        # its versions, newest first: an edit makes a new object, and undo / redo put back older ones
        old = getattr(self, "_wand_versions", None) or []
        self._wand_versions = [] if a is None else ([a] + [b for b in old if b is not a])[:64]

    def last_wand_target(self):
        """The last wand shape, if it is still there and its layer is shown: (layer index, Annotation) or None.
        Whichever of its versions is in the slide's layers now (by object, else by database row); if the
        newest was undone away, the one before it."""
        doc = self.annotations.doc
        if doc is None:
            return None
        for a in getattr(self, "_wand_versions", None) or []:
            for li, layer in enumerate(doc.layers):
                for b in layer.annos:
                    if b is a or (a.id is not None and b.id == a.id):
                        return (li, b) if layer.shown else None
        return None

    def active_wand(self):
        """The wand's active shape: the last wand shape, or the one shape selected (any kind: rectangles,
        ovals, polygons too), while it is selected (the wand selects each shape it makes). A press on it grows
        it, Alt cuts it; with nothing selected a press makes a new shape.
        (layer index, Annotation) or None."""
        t = self.last_wand_target()
        if t is None or not any(g is t[1].geom for g in self.annotations.highlight):
            return None
        return t

    def _wand_key(self):
        """Where the view is and what the wand is set to: what a prepared view depends on besides its pixels
        (those are compared when tiles have come in since, see _wand_source)."""
        t = self.viewportTransform()
        vp = self.viewport()
        return (round(t.m11(), 9), round(t.dx(), 3), round(t.dy(), 3), vp.width(), vp.height(),
                bool(self.tile_item.icc), self.tool_sizes["wand"], id(self.slide))

    def _wand_prep_job(self, key, rgb, valid, dpr):
        """Work out a view's colors and edges (a wand.Prepared) on a worker thread."""
        import threading
        from . import wand
        r = viewer.tool_px(self.tool_sizes["wand"]) / 2 * dpr
        job = {"key": key, "gen": wsi.TILES.gen, "rgb": rgb, "valid": valid, "dpr": dpr, "r": r, "prep": None}

        def work():
            try:
                # normal priority (not below, as the exact edge): a short job a press may wait for, and below normal
                # it got no processor at all while the tile readers kept every core busy (seconds, until Windows
                # boosts a starved thread), holding Python's lock meanwhile, so the window froze too
                p = wand.Prepared(rgb, r, valid)
                p.dpr = dpr
                job["prep"] = p
            except Exception:
                job["prep"] = None
        job["thread"] = threading.Thread(target=work, name="wand-prepare", daemon=True)
        job["thread"].start()
        return job

    def _wand_source(self):
        """The prepared view a stroke can start on now: the one made ahead if the view is where it was and its
        pixels are the same (tiles loading off screen don't count), else one started now from the view as it
        is. Either may still be being worked out: the stroke's own thread waits for it, not this one."""
        key = self._wand_key()
        job = self._wand_prep
        if job is not None and job["key"] == key and job["gen"] == wsi.TILES.gen:
            return job
        rgb, valid, dpr = self.view_image()
        if job is not None and job["key"] == key and np.array_equal(job["rgb"], rgb):
            job["gen"] = wsi.TILES.gen                  # tiles came in, but none that the view shows
            return job
        self._wand_prep = self._wand_prep_job(key, rgb, valid, dpr)
        return self._wand_prep

    def _wand_prepare(self):
        """The view has been still a moment with the wand picked: prepare it ahead (see _wand_source), so a
        press can start brushing at once."""
        if self._tool != "wand" or self._wand is not None or self.slide is None or self.annotations.doc is None:
            return
        self._wand_source()

    def _wand_target(self, pos, vt=None):
        """The shape a stroke starting at `pos` adds to: the active wand shape (see active_wand), if it is in the
        active layer and the press is on it. (layer index, Annotation) or None. `vt`: the view's transform at
        the press (a queued press starts later, maybe on a view moved since)."""
        doc = self.annotations.doc
        t = self.active_wand()
        if t is None or t[0] != doc.active:
            return None
        a = t[1]
        if vt is None:
            vt = self.viewportTransform()
        p = vt.inverted()[0].map(QPointF(pos))
        if a.geom.distance(shapely.Point(p.x(), p.y())) > self.PICK_PX / max(1e-9, vt.m11()):
            return None
        return doc.active, a

    @staticmethod
    def _view_mask(geom, world, size):
        """A shape (slide px) drawn into a bool mask of `size` (height, width), mapped by `world`, holes
        left open. (Any thread.)"""
        import cv2
        m = np.zeros(size, np.uint8)
        k = 4                                           # quarter-pixel precision
        a, b, c, d, dx, dy = world.m11(), world.m21(), world.m12(), world.m22(), world.dx(), world.dy()

        def pts(ring):
            p = np.asarray(ring.coords)
            x = p[:, 0] * a + p[:, 1] * b + dx
            y = p[:, 0] * c + p[:, 1] * d + dy
            return np.round(np.stack([x, y], 1) * k).astype(np.int32)
        for poly in getattr(geom, "geoms", [geom]):
            if poly.geom_type != "Polygon" or poly.is_empty:
                continue
            cv2.fillPoly(m, [pts(poly.exterior)], 1, shift=2)
            for hole in poly.interiors:
                cv2.fillPoly(m, [pts(hole)], 0, shift=2)
        return m.astype(bool)

    # The window's thread only records where the brush goes and shows the newest preview; each stroke has its
    # own thread for everything else: the prepared view, the brush circles, the previews (the circles that
    # arrive while one is worked out are taken together, so it never falls behind) and, after letting go, the
    # quick and the exact outline. A stroke that grows or cuts a shape still being worked out waits for it
    # there, on its own thread.
    @property
    def _wand(self):
        """The stroke being brushed (a dict, see _wand_press), or None. Setting it to anything else drops the
        stroke being brushed (its thread stops); a stroke let go is finish_wand's."""
        return getattr(self, "_wand_cur", None)

    @_wand.setter
    def _wand(self, wd):
        old = getattr(self, "_wand_cur", None)
        if old is not None and old is not wd and not old["released"]:
            with old["lock"]:
                old["stop"] = True
                old["wake"].set()
        self._wand_cur = wd

    def _wand_press(self, pos, mods, held=None):
        """Start a wand stroke. Alt at the press makes it a subtract stroke for the whole drag: what it
        selects is taken out of the last wand shape (only that shape, only where they overlap).

        The window never waits here for an earlier stroke: when what this one does depends on a stroke whose
        shape isn't in yet (and that has no preview to press on), the press is queued instead, with what is
        brushed meanwhile, and starts as soon as that shape is in (_wand_resume; `held` is the queued press).
        Returns True when queued."""
        import threading
        import time
        subtract = self._wand_subtracting(mods)
        if held is None:
            src = self._wand_source()
            vt = QTransform(self.viewportTransform())
        else:
            src, vt = held["source"], held["vt"]           # the view as it was at the press
        dpr = src["dpr"]
        # slide px -> the prepared view's pixels (device pixels)
        world = vt * QTransform.fromScale(dpr, dpr)
        # the stroke let go last, if its shape isn't in the layer yet: a press on its preview grows the shape it
        # will make (no waiting for it here). Otherwise (or for Alt) earlier shapes go in first, a moment at most.
        pending = self._wand_jobs[-1] if self._wand_jobs and self._wand_jobs[-1]["phase"] == "quick" else None
        if pending is not None and (subtract or pending["subtract"] or pending.get("mask") is None
                                    or pending["world"] != world):
            pending = None
        if pending is None and self._wand_jobs:
            if self._wand_blocked():
                return self._wand_defer(pos, mods, src, vt, held)
            self._wand_wait_quick()                      # (shapes that are ready go in now; no waiting)
        if pending is not None:
            m, r = pending["mask"], 3                    # on its preview (within a few device pixels)
            x, y = int(pos.x() * dpr), int(pos.y() * dpr)
            if not m[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1].any():
                if not pending.get("mask_final"):        # its preview may lag its last circles: after its shape
                    if self._wand_blocked():
                        return self._wand_defer(pos, mods, src, vt, held)
                    self._wand_wait_quick()
                pending = None                           # elsewhere: a new shape (that stroke's is the last one)
        target = self.active_wand() if subtract else None
        if subtract and target is None:
            self.wandMessage.emit("No shape selected to cut")
            return False
        if not subtract:
            # a stroke still on its way in (pressed elsewhere): its shape will be the last one, so this one is new
            waiting = self._wand_jobs and self._wand_jobs[-1]["phase"] == "quick"
            target = None if pending is not None or waiting else self._wand_target(pos, vt)
        doc = self.annotations.doc
        c = QColor(doc.layers[doc.active].color) if doc is not None and doc.layers else QColor(theme.SLIDE_TEXT)
        wd = {"source": src, "r": src["r"], "world": world, "dpr": dpr, "target": target,
              "before": target[1].geom if target is not None else None, "subtract": subtract,
              "color": (c.red(), c.green(), c.blue()), "last": QPointF(pos),
              "img": None, "img_at": (0, 0), "path": None, "shown": None, "result": None, "stroke": None,
              "clip": None, "lock": threading.Lock(), "queue": [], "wake": threading.Event(),
              "idle": threading.Event(), "stop": False, "released": False, "after": None,
              "job": {"quick": None, "exact": None, "quick_ready": threading.Event()},
              "emitted": threading.Event(), "phase": "brushing", "note": {}, "pending": pending, "mask": None,
              "level": held.get("level", 0) if held is not None else 0, "wheel": 0, "events": [],
              "t": {"press": held["t_press"] if held is not None else time.perf_counter(),
                    "start": time.perf_counter(), "previews": []}}
        wd["new_level"] = wd["level"] or None           # (turned while the press was queued)
        wd["thread"] = threading.Thread(target=self._wand_work, args=(wd,), name="wand-stroke", daemon=True)
        self._wand = wd
        self._wand_brush(pos)
        wd["thread"].start()
        self._wand_preview_timer.start()
        self._wand_sync_busy()
        return False

    def _wand_blocked(self):
        """Whether putting in the finished strokes' shapes would have to wait (one's quick edge isn't traced
        yet, or it builds on an earlier stroke whose exact edge isn't in). See _wand_wait_quick."""
        for wd in self._wand_jobs:
            if wd["phase"] != "quick":
                continue
            after = wd["after"]
            if after is not None and not after["emitted"].is_set():
                return True
            if not wd["job"]["quick_ready"].is_set():
                return True
        return False

    def _wand_defer(self, pos, mods, src, vt, held):
        """Queue a press (see _wand_press): the stroke being brushed is this record until it can start."""
        import time
        if held is not None:                            # (a queued press still has to wait)
            return True
        self._wand = {"deferred": True, "pos": QPointF(pos), "mods": mods, "source": src, "vt": vt,
                      "moves": [], "released": False, "last": QPointF(pos), "t_press": time.perf_counter(),
                      "level": 0, "wheel": 0}
        self._wand_done_timer.start()
        self._wand_sync_busy()
        return True

    def _wand_resume(self):
        """Start queued presses, oldest first, once they no longer need to wait: with what was brushed
        meanwhile, and let go if the button was. (On the done timer, after shapes have gone in.)"""
        while True:
            held = self._wand if self._wand is not None and self._wand.get("deferred") else None
            d = self._wand_queue[0] if self._wand_queue else held
            if d is None or self._wand_blocked():
                return
            if d is not held:
                self._wand_queue.pop(0)
            cur = None if d is held else self._wand      # a press queued later, its button still down
            self._wand = None
            if self._wand_press(d["pos"], d["mods"], held=d):      # (still has to wait)
                if d is held:
                    self._wand = d
                else:
                    self._wand_queue.insert(0, d)
                    self._wand = cur
                return
            if self._wand is not None:
                for p in d["moves"]:
                    self._wand_brush(p)
                self._wand["last"] = QPointF(d["last"])
                self._wand["t"]["queued"] = True
                if d["released"]:
                    self.finish_wand()
            if d is not held:
                self._wand = cur

    def _wand_waiting(self):
        """Whether a stroke is waiting: queued behind another, or for the view to be prepared (the busy
        pointer shows then)."""
        for wd in (getattr(self, "_wand", None), *getattr(self, "_wand_queue", ()), *getattr(self, "_wand_jobs", ())):
            if wd is None:
                continue
            if wd.get("deferred"):
                return True
            if wd.get("phase", "brushing") in ("brushing", "quick") and wd["source"]["thread"].is_alive():
                return True
        return False

    def _wand_sync_busy(self):
        """The busy pointer on or off, when that changed (see _wand_waiting)."""
        if self._tool == "wand" and self._wand_waiting() != getattr(self, "_wand_busy_on", False):
            self._update_tool_cursor()
        elif self._tool != "wand" and getattr(self, "_wand_busy_on", False):
            self._update_tool_cursor()

    def _wand_brush(self, pos, mods=None):
        """Record a brush circle for the stroke's thread (nothing else here)."""
        wd = self._wand
        with wd["lock"]:
            wd["queue"].append((pos.x() * wd["dpr"], pos.y() * wd["dpr"]))
            wd["idle"].clear()
            wd["wake"].set()
        wd["last"] = QPointF(pos)

    @classmethod
    def _wand_work(cls, wd):
        """A stroke's own thread (see above). Touches no widget: what it makes goes into `wd`."""
        import time
        from . import matting, wand
        job = wd["job"]
        tm = wd["t"]
        try:
            src = wd["source"]
            src["thread"].join()
            tm["view"] = time.perf_counter()
            prep = src["prep"]
            if prep is None:                            # (preparing failed: once more, here)
                prep = wand.Prepared(src["rgb"], src["r"], src["valid"])
                prep.dpr = src["dpr"]
            size = (prep.h, prep.w)
            t = wd["target"]
            base = None
            if t is not None:
                m = cls._view_mask(t[1].geom, wd["world"], size)
                if wd["subtract"]:
                    wd["clip"] = m
                else:
                    base = m
            elif wd["pending"] is not None:              # growing a shape not in the layer yet: its preview
                base = wd["pending"]["mask"].copy()
            stroke = wand.WandStroke(prep, base=base)
            wd["stroke"] = stroke
            wd["base0"] = base
            ev = wd["events"]                           # what was done, in order (kept for a slow stroke's replay)
            ev.append(("start", base is not None, wd["pending"] is not None))
            drag = tm["previews"]                       # each preview's time while brushing
            while True:
                wd["wake"].wait()
                with wd["lock"]:
                    wd["wake"].clear()
                    pts, wd["queue"] = wd["queue"], []
                    released, stop = wd["released"], wd["stop"]
                    level, wd["new_level"] = wd["new_level"], None
                if stop:
                    return
                if released and "seen" not in tm:
                    tm["seen"] = time.perf_counter()    # (after the preview being worked out at the release)
                    tm["left"] = len(pts)
                    tm["cpu0"] = time.thread_time()
                if level is not None:
                    stroke.set_level(level)
                    ev.append(("level", level))
                for x, y in pts:
                    stroke.brush(x, y, prep.radius)
                    ev.append(("brush", x, y))
                tm["circles"] = tm.get("circles", 0) + len(pts)
                if released:
                    tm["brushed"] = time.perf_counter()
                    break
                if level is not None and not pts:       # a new choosiness: its region at once, then its edge
                    rough = stroke.rough()
                    look = cls._wand_look(wd, rough)
                    with wd["lock"]:
                        wd["result"] = look
                if pts or level is not None:
                    t0 = time.perf_counter()
                    mask = stroke.preview()
                    look = cls._wand_look(wd, mask)
                    drag.append(time.perf_counter() - t0)
                    with wd["lock"]:
                        wd["result"] = look
                        wd["mask"] = mask
                        if not wd["queue"] and wd["new_level"] is None:
                            wd["idle"].set()
            # let go. A stroke that grows or cuts a shape still being worked out goes after it: its exact edge
            # first, then this stroke on top of it
            after = wd["after"]
            if after is not None:
                after["emitted"].wait()
                tm["after"] = time.perf_counter()
                if not wd["subtract"]:
                    g = t[1].geom if t is not None else None
                    if g is None and wd["pending"] is not None:      # the shape that stroke made, if any
                        made = wd["pending"]["note"].get("made")
                        g = made[1].geom if made else None
                    stroke.set_base(cls._view_mask(g, wd["world"], size) if g is not None else None)
            else:
                wd["mask"] = stroke.preview()           # its whole selection (the quick edge below reuses it), for
                wd["mask_final"] = True                 # a press on it before its shape is in
            tm["selection"] = time.perf_counter()
            try:
                job["quick"] = stroke.polygon(exact=False)
            except Exception:
                job["quick"] = None
            tm["quick"] = time.perf_counter()
            tm["cpu1"] = time.thread_time()
            tm["looks"] = len(stroke.looks)
            m = wd.get("mask")
            tm["selected"] = int(m.sum()) if m is not None else 0
            tm["level"] = stroke.level
            job["quick_ready"].set()
            # only the exact edge (seconds of matting) below normal priority: the window's thread first when the
            # cores are busy. The brushing and the quick edge above run at normal priority (see _wand_prep_job)
            matting.low_priority()
            try:
                job["exact"] = stroke.polygon()
            except Exception:
                job["exact"] = None
            tm["exact"] = time.perf_counter()
        except Exception:
            pass
        finally:
            job["quick_ready"].set()
            wd["idle"].set()

    @classmethod
    def _wand_look(cls, wd, mask):
        """What a preview mask shows: (image, its place in view pixels, outline path or None). Adding: the
        layer's color, see-through, a firmer edge. Subtracting: only the part inside the shape being cut,
        shaded white with a dashed black and white outline (a selection's look). (Any thread.)"""
        if wd["subtract"]:
            mask = mask & wd["clip"]
            img, at = cls._overlay_image(mask, None)
            return img, at, cls._mask_outline(mask, wd["dpr"])
        img, at = cls._overlay_image(mask, wd["color"])
        return img, at, None

    @staticmethod
    def _overlay_image(mask, color):
        """A mask as a see-through image of its bounding box (plus a pixel): in `color` (r, g, b) with a firmer
        edge, or white shading only (color None). (image or None, (x, y) of its corner in view pixels)."""
        import cv2
        rows, cols = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
        if not len(rows):
            return None, (0, 0)
        h, w = mask.shape
        y0, y1 = max(0, rows[0] - 1), min(h, rows[-1] + 2)
        x0, x1 = max(0, cols[0] - 1), min(w, cols[-1] + 2)
        m = np.ascontiguousarray(mask[y0:y1, x0:x1])
        ch, cw = m.shape
        out = np.zeros((ch, cw, 4), np.uint8)
        if color is None:
            out[..., :3] = 255
            out[..., 3][m] = 110
        else:
            out[..., 0], out[..., 1], out[..., 2] = color
            edge = m & ~cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            alpha = out[..., 3]
            alpha[m] = 80
            alpha[edge] = 235
        return QImage(out.data, cw, ch, cw * 4, QImage.Format_RGBA8888).copy(), (int(x0), int(y0))

    def _wand_overlay(self, mask, white=False):
        """The selection as a see-through image (its bounding box) in the active layer's color, or `white`."""
        doc = self.annotations.doc
        c = QColor(doc.layers[doc.active].color) if doc is not None and doc.layers else QColor(theme.SLIDE_TEXT)
        return self._overlay_image(mask, None if white else (c.red(), c.green(), c.blue()))[0]

    def _wand_refresh(self, wait=False):
        """Show the newest preview the stroke's thread has made (`wait`: first let it catch up with every
        brush circle recorded, for tests)."""
        self._wand_sync_busy()
        wd = self._wand
        if wd is None or wd.get("deferred"):
            self._wand_preview_timer.stop()
            return
        if wait:
            wd["idle"].wait(10)
        with wd["lock"]:
            look = wd["result"]
        if look is not None and look is not wd["shown"]:
            wd["shown"] = look
            wd["img"], wd["img_at"], wd["path"] = look
            self.viewport().update()

    @staticmethod
    def _mask_outline(mask, dpr):
        """The outline of a mask (device pixels) as a QPainterPath in viewport points. (Any thread.)"""
        import cv2
        path = QPainterPath()
        if not mask.any():
            return path
        cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in cs:
            pts = c.reshape(-1, 2)
            if len(pts) < 3:
                continue
            path.addPolygon(QPolygonF([QPointF((x + 0.5) / dpr, (y + 0.5) / dpr) for x, y in pts]))
            path.closeSubpath()
        return path

    def _wand_move(self, pos, mods):
        wd = self._wand
        if (pos - wd["last"]).manhattanLength() >= self.WAND_STEP:
            if wd.get("deferred"):                      # queued (see _wand_press): brushed once it starts
                wd["moves"].append(QPointF(pos))
                wd["last"] = QPointF(pos)
            else:
                self._wand_brush(pos)

    def _wand_wheel(self, e):
        """The wheel while brushing: the stroke less choosy (up) or choosier (down), a notch at a time (a
        touchpad's small steps add up to notches). Each stroke starts at normal."""
        from PySide6.QtCore import Qt
        from . import wand
        wd = self._wand
        d = e.angleDelta()
        # with Alt held (a subtract stroke) Windows and Qt report the wheel as sideways: x instead of y
        dy = d.y() or (d.x() if e.modifiers() & Qt.AltModifier else 0)
        acc = wd.get("wheel", 0) + dy
        steps = int(acc / 120)                          # (towards zero: a part notch waits for the rest)
        wd["wheel"] = acc - steps * 120
        level = max(-wand.LEVELS, min(wand.LEVELS, wd.get("level", 0) - steps))    # (up: less choosy)
        if not steps or level == wd.get("level", 0):
            return
        wd["level"] = level
        if wd.get("deferred"):                          # queued: applied when it starts
            return
        with wd["lock"]:
            wd["new_level"] = level
            wd["idle"].clear()
            wd["wake"].set()

    def _draw_wand(self, painter):
        # what a subtract stroke works on: the last wand shape, outlined while Alt is held or a subtract
        # stroke is under way (it shows which shape will be cut before anything happens)
        sub = next((wd for wd in (self._wand, *self._wand_jobs) if wd is not None and wd.get("subtract")
                    and wd.get("img") is not None), None)
        if (self._tool == "wand" and self._cut_alt and self._wand is None) or sub is not None:
            t = sub["target"] if sub is not None else self.active_wand()
            if t is not None:
                # its outline is made once per shape (big wand shapes have thousands of points), then moved with the view
                c = getattr(self, "_cut_path", None)
                if c is None or c[0] is not t[1].geom:
                    c = self._cut_path = (t[1].geom, geom_path(t[1].geom))
                painter.save()
                painter.setRenderHint(QPainter.Antialiasing)
                self._draw_ants(painter, self.viewportTransform().map(c[1]), 1.6)
                painter.restore()
        for wd in (*self._wand_jobs, self._wand):         # shapes about to go in, then the stroke
            if wd is None or wd.get("img") is None:
                continue
            img, d = wd["img"], wd["dpr"]
            x, y = wd["img_at"]
            painter.drawImage(QRectF(x / d, y / d, img.width() / d, img.height() / d), img)
            if wd.get("path") is not None and not wd["path"].isEmpty():
                painter.save()
                painter.setRenderHint(QPainter.Antialiasing)
                self._draw_ants(painter, wd["path"])
                painter.restore()

    def cancel_wand(self):
        self._wand = None                               # (its thread stops)
        self._wand_preview_timer.stop()
        self._wand_sync_busy()
        self.viewport().update()

    def finish_wand(self):
        """End the stroke. Its shape goes in with the preview's quick edge as soon as the stroke's thread has
        traced it, and the exact edge (matting, on the same thread) replaces it when it is ready, as the same
        edit: wandShape twice, final False then True. The last preview stays until the first."""
        import time
        wd = self._wand
        self._wand_preview_timer.stop()
        if wd is None:
            return
        if wd.get("deferred"):                          # queued: let go, it starts when it can (_wand_resume)
            wd["released"] = True
            self._wand = None
            self._wand_queue.append(wd)
            self._wand_done_timer.start()
            return
        wd["t"]["release"] = time.perf_counter()
        self._wand_refresh()                            # the newest preview, shown until the shape is in
        with wd["lock"]:
            wd["released"] = True
            if (wd["target"] is not None or wd["pending"] is not None) and self._wand_jobs:
                wd["after"] = self._wand_jobs[-1]       # it builds on a shape that may still be being worked out
            wd["wake"].set()
        self._wand = None
        # its thread watched until its shape is in: a slow one gets where it was and who used the processor
        wd["watch"] = sessionlog.watch("wand stroke after letting go", wd["thread"], SLOW_STROKE)
        wd["phase"] = "quick"                           # quick: nothing in the layer yet; exact: the quick shape is
        self._wand_jobs.append(wd)
        self._wand_done_timer.start()
        self._wand_sync_busy()
        self.viewport().update()

    def wand_busy(self):
        """Whether a wand shape is still being worked out (its quick or exact edge), or a stroke let go is
        queued behind one."""
        return bool(self._wand_jobs or self._wand_queue)

    def wand_wait(self):
        """Finish every wand shape being worked out now, exact edges included (waiting for them, in order),
        and the strokes let go that were queued behind them."""
        while getattr(self, "_wand_jobs", None) or getattr(self, "_wand_queue", None):
            if self._wand_jobs:
                self._wand_jobs[0]["thread"].join()
            self._wand_check_done()

    def _wand_wait_quick(self):
        """Put in every finished stroke's shape now, with its quick edge (waiting a moment for it if need be;
        one that builds on an earlier stroke first needs that one's exact edge)."""
        for wd in list(self._wand_jobs):
            if wd["phase"] != "quick" or wd not in self._wand_jobs:
                continue
            after = wd["after"]
            while after is not None and not after["emitted"].is_set() and self._wand_jobs:
                self._wand_jobs[0]["thread"].join()
                self._wand_check_done()
            wd["job"]["quick_ready"].wait()
            self._wand_check_done()

    def _wand_check_done(self):
        """Hand over what is ready, in stroke order: a stroke's quick shape, later its exact one."""
        for wd in list(self._wand_jobs):
            job = wd["job"]
            if wd["phase"] == "quick":
                if not job["quick_ready"].is_set():
                    break                               # an earlier stroke's shape goes in first
                wd["phase"] = "exact"
                wd["img"] = wd["path"] = None           # the shape itself shows from now on
                self._wand_emit(wd, job["quick"], final=False)
                self._wand_log(wd, final=False)
                self._wand_slow(wd)
                self.viewport().update()
            if wd["phase"] == "exact" and not wd["thread"].is_alive():
                self._wand_jobs.remove(wd)
                try:
                    self._wand_emit(wd, job["exact"], final=True)
                finally:
                    wd["emitted"].set()                 # a stroke building on it can go on
                self._wand_log(wd, final=True)
        self._wand_resume()
        self._wand_sync_busy()
        if not self._wand_jobs and not self._wand_queue and not (self._wand and self._wand.get("deferred")):
            self._wand_done_timer.stop()

    @staticmethod
    def _wand_log(wd, final):
        """A stroke's timings to the session log: when its shape went in, and its exact edge."""
        tm = wd["t"]
        rel = tm.get("release")
        if rel is None:
            return
        import time
        now = time.perf_counter()
        if final:
            m = f" (matting {tm['exact'] - tm['quick']:.2f} s)" if "exact" in tm and "quick" in tm else ""
            sessionlog.log("wand", f"exact edge in {now - rel:.2f} s after letting go{m}")
            return
        parts = []
        if tm.get("queued"):
            parts.append(f"queued behind the last stroke {tm['start'] - tm['press']:.2f} s")
        if "view" in tm:
            parts.append(f"view ready {tm['view'] - tm['start']:.2f} s after the press")
        parts.append(f"let go after {rel - tm['press']:.2f} s")
        parts.append(f"shape in {now - rel:.2f} s after letting go" + WandTool._wand_steps(tm, rel))
        prev = tm.get("previews") or []
        if prev:
            parts.append(f"while brushing {len(prev)} previews, {1000 * sum(prev) / len(prev):.0f} ms on average, "
                         f"longest {1000 * max(prev):.0f} ms")
        src = wd.get("source") or {}
        rgb = src.get("rgb")
        size = f"view {rgb.shape[1]} x {rgb.shape[0]} px, " if rgb is not None else ""
        lv = tm.get("level") or 0
        parts.append(f"{size}brush {wd.get('r', 0):.0f} px, {tm.get('circles', 0)} circles, {tm.get('looks', 0)} looks, "
                     f"{tm.get('selected', 0):,} px selected"
                     + (f", {abs(lv)} {'notch' if abs(lv) == 1 else 'notches'} {'choosier' if lv > 0 else 'less choosy'}"
                        if lv else ""))
        sessionlog.log("wand", "; ".join(parts))

    @staticmethod
    def _wand_steps(tm, rel):
        """Where the time after letting go went: ' (finishing a preview 0.3 s, ...; processor 0.4 s)'."""
        steps, at = [], rel
        for key, what in (("seen", "finishing a preview"), ("brushed", f"{tm.get('left', 0)} circles left"),
                          ("after", "waiting for the stroke before"), ("selection", "selection"),
                          ("quick", "outline")):
            if key in tm:
                steps.append(f"{what} {max(0.0, tm[key] - at):.2f} s")
                at = tm[key]
        if "cpu0" in tm and "cpu1" in tm and "seen" in tm and "quick" in tm:
            steps.append(f"processor {tm['cpu1'] - tm['cpu0']:.2f} s of {tm['quick'] - tm['seen']:.2f} s")
        return f" ({', '.join(steps)})" if steps else ""

    def _wand_slow(self, wd):
        """The stroke's watch ends as its shape goes in; if that took SLOW_STROKE s or more: where its thread was
        and who used the processor (the session log), and the stroke kept to replay (logs/wand-replays)."""
        token = wd.pop("watch", None)
        if token is None:
            return
        tm = wd["t"]
        cpu = tm["cpu1"] - tm["cpu0"] if "cpu1" in tm and "cpu0" in tm else None
        text = sessionlog.watch_done(token, cpu)
        if text is None:
            return
        sessionlog.log("slow", text)
        try:
            path = save_replay(wd)
            if path is not None:
                sessionlog.log("slow", f"wand stroke kept to replay: {path.name}")
        except Exception as e:
            sessionlog.log("slow", f"(couldn't keep the wand stroke to replay: {e})")

    def _wand_emit(self, wd, g, final):
        """A stroke's outline (view pixels) -> wandShape, in slide pixels."""
        if g is None or g.is_empty or self.slide is None or wd["note"].get("skip"):
            return
        inv = wd["world"].inverted()[0]                 # view pixels -> slide pixels
        g = shapely.affinity.affine_transform(g, [inv.m11(), inv.m21(), inv.m12(), inv.m22(), inv.dx(), inv.dy()])
        g = anno.polygonal(g.intersection(anno.box(0, 0, self.slide.width, self.slide.height)))
        if g.is_empty:
            return
        if wd["target"] is None and wd["pending"] is not None and not wd.get("resolved"):
            wd["resolved"] = True                       # grows the shape the stroke before made, if it made one
            made = wd["pending"]["note"].get("made")
            doc = self.annotations.doc
            if made and doc is not None:
                layer, a = made[0], made[1]
                li = next((i for i, x in enumerate(doc.layers) if x is layer), None)
                if li is not None and any(x is a for x in layer.annos):
                    wd["target"] = (li, a)
        if wd["target"] is not None and not final:
            # the shape as it is now (an earlier stroke's exact edge may have come in since the press)
            wd["before"] = wd["target"][1].geom
        if wd.get("subtract"):                          # Alt: taken out of the last wand shape
            g = anno.polygonal(g.intersection(wd["before"]))
            if g.is_empty:
                return
            op = "cut"
        elif wd["target"] is not None:                  # started on the last wand shape: it grows
            op = "grow"
        else:
            op = "add"
            x0, y0, x1, y1 = g.bounds
            k = wd["world"].m11() / wd["dpr"]           # slide px -> screen points
            if (x1 - x0) * k < viewer.MIN_SHAPE_PX or (y1 - y0) * k < viewer.MIN_SHAPE_PX:
                wd["note"]["skip"] = not final          # a stray click: nothing, now or later
                return
        self.wandShape.emit({"op": op, "geom": g, "target": wd["target"], "before": wd["before"], "final": final,
                             "stroke": wd["note"]})


# (at the bottom: viewer.py imports WandTool from here, so the viewer module is reached at call time for the
# helpers it shares with the other tools: tool_px, MIN_SHAPE_PX)
from . import viewer  # noqa: E402
