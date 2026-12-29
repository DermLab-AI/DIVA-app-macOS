"""The slide in the viewer: a QGraphicsItem that draws the slide's tiles at the pyramid level matching the
zoom, from the tile cache (slides.py loads them in the background), with the display levels and color
profile applied, fading tiles in as they arrive."""

import time

from PySide6.QtCore import QPointF, QRectF, QTimer, Qt
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import QGraphicsItem

from . import display, slides as wsi, theme


SLIDE_W, SLIDE_H = 4000, 2800   # scene size with no slide open


class TiledSlideItem(QGraphicsItem):
    """A real slide, drawn from tiles at the pyramid level that matches the zoom.

    Still: each on-screen tile of the right level is drawn at full screen resolution; where one is
    missing or fading in, the best coarser data in memory (or the thumbnail) fills just its area.

    Moving (panning, zooming, dragging the overview): the slide is drawn into a reduced-resolution
    frame (one pixel per interface point, about a fifth of the pixels on a 225 % screen), which is
    scaled up to the screen. While panning, that frame is shifted and only the strip that slid into
    view is drawn. About 150 ms after the view stops, one full-resolution frame replaces it.

    Loading, most urgent first (see slides.TileLoader priorities):
      COVER      the few tiles two levels coarser that cover the view, so a blur is always ready
      VISIBLE    the view's tiles, nearest the center first
      NEIGHBOR  a ring of tiles around the view (reaching further ahead while panning, if enabled)
      FINER      when the view is still: the next finer level around the center, for zooming in
    Anything no longer wanted is dropped from the queue whenever the view moves."""
    FADE_MS = 110                    # sharp tiles fade in over the placeholder in this long
    HOLD_MS = 100                    # after a jump, arriving tiles wait this long for the rest of the view
    RING = 1                         # neighbor tiles around the view
    SETTLE_MS = 150                  # full resolution this long after the view stops moving

    def __init__(self):
        super().__init__()
        self.slide = None
        self.icc = True                  # draw color-corrected tiles when the slide has a profile
        self.levels = None               # display levels (display.Levels) applied when drawn, or None
        self._lv_cache = {}              # CPU path: (image key, levels) -> the image through the levels
        self.reduce_while_moving = True  # draw a reduced-resolution frame while the view moves
        self.prefetch_ahead = True       # while panning, prefetch further in the direction of travel
        self.setFlag(QGraphicsItem.ItemUsesExtendedStyleOption, True)
        wsi.TILES.updated.connect(self.update)
        self.last_level = None           # for tests: the level drawn last
        self.stats = {}                  # last paint: time, tiles wanted / missing (benchmarks and tests)
        self._last_centre = None
        self._motion = QPointF(0, 0)     # recent pan direction, in scene px per paint
        self._fade_timer = QTimer(singleShot=True, interval=16, timeout=self.update)
        self._last_scale = None
        self.zooming = False             # the zoom changed recently: fast filtering
        self.moving = False              # the view moved recently: reduced-resolution frame
        self._settle = QTimer(singleShot=True, interval=self.SETTLE_MS, timeout=self._settled)
        self._frame = None               # (QImage, state) of the reduced-resolution frame
        self._shown = {}                 # tile key -> (arrival shown, fade start or None), see _draw
        self._wake = None                # ms until held tiles should be shown (set by _draw)
        self.gpu = None                  # gpu.GpuSlideLayer drawing the tiles instead (see SlideViewer)
        self.extra_requests = None       # f() -> [(slide, priority, level, col, row, icc)]: other panes' tiles
                                         # (registered slides side by side), loaded with this view's
        self._hold_timer = QTimer(singleShot=True, timeout=self.update)

    def note_motion(self):
        """The view moved (pan, zoom, overview drag): draw cheaply until it has been still a moment."""
        self.moving = True
        self._settle.start()

    def _settled(self):
        self.moving = self.zooming = False
        self._frame = None
        self.update()

    def invalidate(self):
        """Forget the reduced-resolution frame (color setting or slide changed)."""
        self._frame = None
        self.update()

    def _lv(self, img):
        """CPU path: `img` (a tile, QImage) as shown through the display levels (cached), or as is."""
        lv = self.levels
        if lv is None or img is None:
            return img
        key = (img.cacheKey(), lv.key())
        out = self._lv_cache.pop(key, None)
        if out is None:
            out = display.apply(img, lv.lut())
            if len(self._lv_cache) > 600:                            # oldest first
                for k in list(self._lv_cache)[:200]:
                    del self._lv_cache[k]
        self._lv_cache[key] = out
        return out

    def thumb(self, icc, slide=None):
        """The slide's thumbnail (QPixmap) as shown: through the display levels when they are on. `slide`: another
        slide's, through the same levels (another pane's overview)."""
        slide = slide or self.slide
        pm = slide.thumb_pixmap(icc)
        lv = self.levels
        if lv is None or pm.isNull():
            return pm
        key = ("thumb", id(slide), icc, lv.key())
        out = self._lv_cache.get(key)
        if out is None:
            from PySide6.QtGui import QPixmap
            out = self._lv_cache[key] = QPixmap.fromImage(display.apply(pm.toImage(), lv.lut()))
        return out

    def set_slide(self, slide):
        self.prepareGeometryChange()
        self.slide = slide
        self._last_centre = None
        self._frame = None
        self.setVisible(slide is not None)
        self.update()

    def boundingRect(self):
        s = self.slide
        return QRectF(0, 0, s.width, s.height) if s else QRectF()

    @staticmethod
    def _tile_range(ds, rect, level_dims):
        """Columns and rows of the tiles at one level that touch a scene rect."""
        span = wsi.TILE * ds
        lw, lh = level_dims
        c0, r0 = max(0, int(rect.left() // span)), max(0, int(rect.top() // span))
        c1 = min((lw - 1) // wsi.TILE, int(rect.right() // span))
        r1 = min((lh - 1) // wsi.TILE, int(rect.bottom() // span))
        return c0, c1, r0, r1

    # ------------------------------------------------------------------ drawing
    def _draw(self, painter, world, exposed, level, fade, dpr=1.0):
        """Draw the tiles of `level` touching `exposed` (scene rect) with `painter`, whose coordinates
        are interface points mapped by `world`. Returns (missing tiles sorted by distance, busy), busy
        meaning tiles are waiting to be shown or fading in, so another frame is needed soon.

        Never smoothed: past 1:1 the slide's own pixels show as crisp squares.

        Where sharp tiles aren't ready, one placeholder layer is drawn first for that whole area: the
        sharpest coarser level that covers it completely (whole tiles, no cut-out pieces, so there are
        no seams), else the thumbnail. With `fade`, sharp tiles that arrive are held back until the view
        is complete or HOLD_MS has passed, then fade in together instead of popping in one by one."""
        s, T = self.slide, wsi.TILES
        icc = self.icc and s.has_icc()
        now = time.perf_counter()

        # Every edge is placed on a whole *screen* pixel (device pixels, `dpr` per interface point), not a
        # whole interface point: at 225 % scaling a point edge lands mid-pixel, Qt then rounds each tile
        # and clip on its own, and neighbors can disagree by a pixel, leaving gaps. Here two tiles that
        # share an edge get the same integer, and the painter below works in device pixels directly.
        def dest_of(r_scene):
            r = world.mapRect(r_scene)
            x0, y0 = round(r.left() * dpr), round(r.top() * dpr)
            x1, y1 = round(r.right() * dpr), round(r.bottom() * dpr)
            return QRectF(x0, y0, x1 - x0, y1 - y0)

        ds = s.downsamples[level]
        span = wsi.TILE * ds
        c0, c1, r0, r1 = self._tile_range(ds, exposed, s.level_dims[level])
        centre = exposed.center()
        shown = self._shown
        has_icc = s.has_icc()
        tiles = []          # (scene rect, tile or None, opacity or None while held, other-color tile or None)
        missing, pending = [], []
        base_area = QRectF()
        n_all = 0
        for row in range(r0, r1 + 1):
            for col in range(c0, c1 + 1):
                n_all += 1
                key = T.key(s, level, col, row, icc)
                pm = T.get(key)
                if pm is None:
                    other = T.get(T.key(s, level, col, row, not icc)) if has_icc else None
                    ref = other
                    r_scene = (QRectF(col * span, row * span, ref.width() * ds, ref.height() * ds) if ref is not None
                               else QRectF(col * span, row * span, span, span))
                    cx, cy = (col + 0.5) * span, (row + 0.5) * span
                    missing.append(((cx - centre.x()) ** 2 + (cy - centre.y()) ** 2, col, row, key))
                    tiles.append((r_scene, None, None, other))
                    if other is None:
                        base_area = base_area.united(r_scene)
                    continue
                r_scene = QRectF(col * span, row * span, pm.width() * ds, pm.height() * ds)
                # shown[key] = (the arrival it was shown for, when its fade began or None: no fade). A tile
                # counts as new again only when it really arrived again (dropped from memory, reloaded).
                born = T.born.get(key, 0)
                rec = shown.get(key)
                if rec is not None and rec[0] != born:
                    rec = None
                if rec is None:
                    if not fade:                                     # cheap frames while moving: show at once
                        shown[key] = (born, None)
                        tiles.append((r_scene, pm, 1.0, None))
                        continue
                    pending.append(key)
                    other = T.get(T.key(s, level, col, row, not icc)) if has_icc else None
                    tiles.append((r_scene, pm, None, other))
                    if other is None:
                        base_area = base_area.united(r_scene)
                    continue
                a = 1.0 if rec[1] is None else (now - rec[1]) * 1000 / self.FADE_MS
                if a >= 1.0:
                    tiles.append((r_scene, pm, 1.0, None))
                    continue
                other = T.get(T.key(s, level, col, row, not icc)) if has_icc else None
                if other is None:
                    base_area = base_area.united(r_scene)
                tiles.append((r_scene, pm, a, other))
        busy = False
        self._wake = None
        if pending:
            # Hold and fade only after a jump (most of a still view missing): the view then sharpens in
            # one step. While panning, or when only a few tiles are missing, tiles show as they arrive.
            after_jump = not self.moving and (len(missing) + len(pending)) * 2 >= n_all
            waited = (now - min(T.born.get(k, now) for k in pending)) * 1000
            if after_jump and missing and waited < self.HOLD_MS:
                self._wake = self.HOLD_MS - waited                  # look again once, when the hold ends
            else:
                start = now if after_jump else None
                for k in pending:
                    shown[k] = (T.born.get(k, 0), start)
                first = 0.0 if after_jump else 1.0
                tiles = [(r, pm, first if (a is None and pm is not None) else a, o) for r, pm, a, o in tiles]
                busy = after_jump
        if len(shown) > 8192:                                        # forget tiles no longer in memory
            for k in [k for k in shown if k not in T.cache]:
                del shown[k]

        painter.save()
        painter.setRenderHint(QPainter.Antialiasing, False)          # no hairline seams between tiles
        painter.setRenderHint(QPainter.SmoothPixmapTransform, False)
        painter.resetTransform()                                     # draw on whole pixels
        if dpr != 1.0:
            painter.scale(1.0 / dpr, 1.0 / dpr)                      # coordinates below are device pixels
        if not base_area.isEmpty():
            self._draw_base(painter, base_area.intersected(exposed), level, icc, dest_of)
        for r_scene, pm, a, other in tiles:
            if other is not None and (pm is None or a is None or a < 1.0):   # color setting just switched
                r_o = QRectF(r_scene.x(), r_scene.y(), other.width() * ds, other.height() * ds)
                painter.drawImage(dest_of(r_o), self._lv(other), QRectF(other.rect()))
            if pm is None or a is None or a <= 0.0:
                continue
            if a < 1.0:
                busy = True
                painter.setOpacity(a)
                painter.drawImage(dest_of(r_scene), self._lv(pm), QRectF(pm.rect()))
                painter.setOpacity(1.0)
            else:
                painter.drawImage(dest_of(r_scene), self._lv(pm), QRectF(pm.rect()))
        painter.restore()
        missing.sort()
        return missing, busy

    def _draw_base(self, painter, area, level, icc, dest_of):
        """The placeholder under tiles not shown yet: the sharpest coarser level that has every tile for
        `area` in memory, drawn as whole tiles; if no level is complete, the thumbnail with whatever
        coarse tiles there are on top (coarsest first)."""
        s, T = self.slide, wsi.TILES
        if area.isEmpty():
            return
        top = s.level_count - 1

        def tiles_of(lv):
            dsl = s.downsamples[lv]
            span_l = wsi.TILE * dsl
            c0, c1, r0, r1 = self._tile_range(dsl, area, s.level_dims[lv])
            got, complete = [], True
            for row in range(r0, r1 + 1):
                for col in range(c0, c1 + 1):
                    pm = T.get(T.key(s, lv, col, row, icc))
                    if pm is None and s.has_icc():
                        pm = T.get(T.key(s, lv, col, row, not icc))
                    if pm is None:
                        complete = False
                    else:
                        got.append((QRectF(col * span_l, row * span_l, pm.width() * dsl, pm.height() * dsl), pm))
            return got, complete

        painter.save()
        painter.setClipRect(dest_of(area).adjusted(-1, -1, 1, 1), Qt.IntersectClip)   # a pixel extra: sharp tiles cover it
        layers = []
        complete = False
        for lv in range(level + 1, top + 1):                         # sharpest first; stop at a complete one
            got, complete = tiles_of(lv)
            layers.append(got)
            if complete:
                break
        if not complete:                                             # the thumbnail underneath everything
            part = area.intersected(QRectF(0, 0, s.width, s.height))
            thumb = self.thumb(icc)
            if thumb.isNull():
                painter.fillRect(dest_of(part), QColor(s.background))
            else:
                kx, ky = thumb.width() / s.width, thumb.height() / s.height
                src = QRectF(part.x() * kx, part.y() * ky, part.width() * kx, part.height() * ky)
                painter.drawPixmap(dest_of(part), thumb, src.intersected(QRectF(thumb.rect())))
        for got in reversed(layers):                                 # coarsest first, sharper on top
            for r, pm in got:
                painter.drawImage(dest_of(r), self._lv(pm), QRectF(pm.rect()))
        painter.restore()

    def _missing(self, exposed, level):
        """The view's tiles of `level` not yet in memory (in the wanted color), nearest the center first."""
        s, T = self.slide, wsi.TILES
        icc = self.icc and s.has_icc()
        ds = s.downsamples[level]
        span = wsi.TILE * ds
        centre = exposed.center()
        c0, c1, r0, r1 = self._tile_range(ds, exposed, s.level_dims[level])
        out = []
        for row in range(r0, r1 + 1):
            for col in range(c0, c1 + 1):
                key = T.key(s, level, col, row, icc)
                if key not in T.cache:
                    cx, cy = (col + 0.5) * span, (row + 0.5) * span
                    out.append(((cx - centre.x()) ** 2 + (cy - centre.y()) ** 2, col, row, key))
        out.sort()
        return out

    def _paint_frame(self, painter, world, exposed, level, widget):
        """While moving: draw into a reduced-resolution frame, reusing the last one when only panned."""
        s, T = self.slide, wsi.TILES
        w, h = widget.width(), widget.height()
        origin = world.map(QPointF(0, 0))                            # where the slide's corner is, in points
        state = (id(s), round(world.m11(), 12), self.icc and s.has_icc(), w, h,
                 self.levels.key() if self.levels is not None else None, T.gen)     # (tile generation last)
        frame = None
        missing = None
        if self._frame is not None and self._frame[1][0] == state:
            old, (_st, old_origin) = self._frame
            dx, dy = origin.x() - old_origin.x(), origin.y() - old_origin.y()
            ix, iy = round(dx), round(dy)
            if abs(dx - ix) < 1e-3 and abs(dy - iy) < 1e-3 and abs(ix) < w and abs(iy) < h:
                if ix == 0 and iy == 0:
                    frame = old
                else:                                                # shift, then draw only what slid in
                    frame = QImage(w, h, QImage.Format_RGB32)
                    frame.fill(QColor(theme.CANVAS))
                    p = QPainter(frame)
                    p.drawImage(ix, iy, old)
                    strips = []
                    if ix > 0:
                        strips.append(QRectF(0, 0, ix, h))
                    elif ix < 0:
                        strips.append(QRectF(w + ix, 0, -ix, h))
                    if iy > 0:
                        strips.append(QRectF(0, 0, w, iy))
                    elif iy < 0:
                        strips.append(QRectF(0, h + iy, w, -iy))
                    inv = world.inverted()[0]
                    full = QRectF(0, 0, s.width, s.height)
                    for r in strips:
                        part = inv.mapRect(r).intersected(full)
                        if part.isEmpty():
                            continue
                        p.save()
                        p.setClipRect(r)
                        self._draw(p, world, part, level, False)
                        p.restore()
                    p.end()
        if frame is None:                                            # zoomed, new tiles arrived, or first frame
            frame = QImage(w, h, QImage.Format_RGB32)
            frame.fill(QColor(theme.CANVAS))
            p = QPainter(frame)
            missing, _ = self._draw(p, world, exposed, level, False)
            p.end()
        self._frame = (frame, (state, origin))
        # scale the frame up to the screen: only the slide's part (drawBackground fills the rest)
        target = world.mapRect(QRectF(0, 0, s.width, s.height)).intersected(QRectF(0, 0, w, h))
        painter.save()
        painter.resetTransform()
        painter.setRenderHint(QPainter.SmoothPixmapTransform, False)
        painter.drawImage(target, frame, target)
        painter.restore()
        return missing if missing is not None else self._missing(exposed, level)

    def paint(self, painter, option, widget=None):
        s = self.slide
        if s is None or s.error:
            return
        t_start = time.perf_counter()
        T = wsi.TILES
        icc = self.icc and s.has_icc()
        full = QRectF(0, 0, s.width, s.height)
        exposed = option.exposedRect.intersected(full)
        if exposed.isEmpty():
            return
        world = painter.worldTransform()
        dpr = widget.devicePixelRatioF() if widget is not None else 1.0
        level = s.level_for(1.0 / max(1e-9, world.m11() * dpr))
        self.last_level = level
        top = s.level_count - 1
        scale = world.m11()
        if self._last_scale is not None and abs(scale - self._last_scale) > 1e-9 * scale:
            self.zooming = True
            self.note_motion()
        self._last_scale = scale

        # which way the view is moving (for prefetching ahead), smoothed over a few frames
        centre = exposed.center()
        if self._last_centre is not None:
            d = centre - self._last_centre
            self._motion = self._motion * 0.5 + d * 0.5
        self._last_centre = centre
        panning = abs(self._motion.x()) + abs(self._motion.y()) > 1e-6 * s.width

        gpu = self.gpu if self.gpu is not None and self.gpu.ok else None
        reduced = (gpu is None and self.reduce_while_moving and self.moving and widget is not None
                   and dpr > 1.01)
        fading = False
        if gpu is not None:              # the GPU layer underneath draws the tiles; only schedule loading
            self._frame = None
            missing = self._missing(exposed, level)
            gpu.update()
        elif reduced:
            missing = self._paint_frame(painter, world, exposed, level, widget)
        else:
            self._frame = None
            missing, fading = self._draw(painter, world, exposed, level, True, dpr)
        ds = s.downsamples[level]
        span = wsi.TILE * ds
        c0, c1, r0, r1 = self._tile_range(ds, exposed, s.level_dims[level])
        self.stats = {"ms": (time.perf_counter() - t_start) * 1000, "level": level,
                      "tiles": (c1 - c0 + 1) * (r1 - r0 + 1), "missing": len(missing), "reduced": reduced}
        if fading:
            self._fade_timer.start()
        elif self._wake is not None:                                   # one wake-up, not a repaint every frame
            self._hold_timer.start(int(self._wake) + 1)

        # ---- what to load: cover, visible, neighbors, finer --------------------------------
        requests = []
        cover = min(top, level + 2)
        if cover > level:
            cc0, cc1, cr0, cr1 = self._tile_range(s.downsamples[cover], exposed, s.level_dims[cover])
            for row in range(cr0, cr1 + 1):
                for col in range(cc0, cc1 + 1):
                    requests.append((wsi.COVER, cover, col, row))
        for _, col, row, _key in missing:
            requests.append((wsi.VISIBLE, level, col, row))
        ring = QRectF(exposed).adjusted(-span * self.RING, -span * self.RING, span * self.RING, span * self.RING)
        mx, my = self._motion.x(), self._motion.y()
        if panning and self.prefetch_ahead:                          # reach further ahead of the pan
            ahead = 2 * span
            ring = ring.adjusted(-ahead if mx < 0 else 0, -ahead if my < 0 else 0,
                                 ahead if mx > 0 else 0, ahead if my > 0 else 0)
        lead = 8 if self.prefetch_ahead else 0
        nc0, nc1, nr0, nr1 = self._tile_range(ds, ring, s.level_dims[level])
        ahead_pts = []
        for row in range(nr0, nr1 + 1):
            for col in range(nc0, nc1 + 1):
                if c0 <= col <= c1 and r0 <= row <= r1:
                    continue
                cx, cy = (col + 0.5) * span, (row + 0.5) * span
                ahead_pts.append(((cx - centre.x() - mx * lead) ** 2 + (cy - centre.y() - my * lead) ** 2, col, row))
        for _, col, row in sorted(ahead_pts):
            requests.append((wsi.NEIGHBOUR, level, col, row))
        if not panning and not self.moving and not missing and level > 0:   # settled: ready for zooming in
            inner = QRectF(exposed)
            inner.setSize(exposed.size() * 0.5)
            inner.moveCenter(centre)
            fc0, fc1, fr0, fr1 = self._tile_range(s.downsamples[level - 1], inner, s.level_dims[level - 1])
            for row in range(fr0, fr1 + 1):
                for col in range(fc0, fc1 + 1):
                    requests.append((wsi.FINER, level - 1, col, row))
        wanted = {T.key(s, lv, col, row, icc) for _p, lv, col, row in requests}
        wanted |= T.pinned_keys(s)
        extra = self.extra_requests() if self.extra_requests is not None else []
        for sl, _p, lv, col, row, ic in extra:          # other panes': kept too, or they'd be canceled here
            wanted.add(T.key(sl, lv, col, row, ic))
        for sl in {id(r[0]): r[0] for r in extra}.values():
            wanted |= T.pinned_keys(sl)
        T.keep_only(wanted)
        for prio, lv, col, row in requests:
            T.request(s, lv, col, row, prio, icc)
        for sl, prio, lv, col, row, ic in extra:
            T.request(sl, lv, col, row, prio, ic)
