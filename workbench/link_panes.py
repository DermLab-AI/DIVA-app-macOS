"""The panes other than the active one (registered slides side by side; see linked.py): a see-through widget over
each, above the GPU layer that draws its slide. It draws the pane's label, overview, the scale bar (bottom-left pane)
and the linked crosshair, and lines where it meets other panes.

Mouse: dragging pans all the panes (the active view moves by the same screen distance: every pane shows its tissue the
same way up and at the same size); the wheel zooms them at the point under the pointer; a click (no drag) makes this
pane the active one, which the main window does (SlideViewer.paneActivated); the overview moves the view there."""
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QCursor, QPainter, QPainterPath, QPen, QPolygonF, QWheelEvent
from PySide6.QtWidgets import QWidget

from . import linked, theme

def draw_pane_caption(painter, w, name, reference, active=False):
    """A fixed caption, independent of the scaled image and its label sticker."""
    title = ("Reference" if reference else "Linked") + (", active" if active else "") + f": {name}"
    painter.setFont(theme.font(10.5))
    fm = painter.fontMetrics()
    text = fm.elidedText(title, Qt.ElideMiddle, max(0, w - 28))
    width = fm.horizontalAdvance(text) + 12
    rect = QRectF((w - width) / 2, 8, width, 21)
    painter.setPen(Qt.NoPen)
    painter.setBrush(QColor(theme.HUD_BG))
    painter.drawRoundedRect(rect, 4, 4)
    painter.setPen(QColor(theme.TEXT))
    painter.drawText(rect.adjusted(6, 0, -6, 0), Qt.AlignVCenter, text)


CLICK_PX = 4                # moved less than this between press and release: a click (activates the pane)


class PaneOverlay(QWidget):
    def __init__(self, viewer, k):
        super().__init__(viewer)
        self.viewer, self.k = viewer, k
        self.setAttribute(Qt.WA_NoSystemBackground)
        self.setMouseTracking(True)
        self.setCursor(QCursor(Qt.OpenHandCursor))
        self._press = None          # (start pos, last pos, on the overview)
        self._mm_cache = None
        self._anno_paths = {}

    @property
    def slide(self):
        return self.viewer.link.slides[self.k]

    def transform(self):
        """This pane's slide px -> its own px, or None."""
        t = self.viewer.pane_transform(self.k)
        if t is None:
            return None
        from PySide6.QtGui import QTransform
        return t * QTransform.fromTranslate(-self.x(), -self.y())

    # ---- overview (as the viewer's, at this pane's top right)
    def overview_rect(self):
        v = self.viewer
        if not (v.show_minimap and v.link is not None):
            return None
        from .viewer import MARGIN
        tw, th = v.overview_size(self.slide)
        return QRectF(self.width() - tw - MARGIN - 4, MARGIN + 4, tw, th)

    def _overview_pixmap(self, r):
        v, s = self.viewer, self.slide
        icc = v.tile_item.icc and s.has_icc()
        lv = v.tile_item.levels
        key = (id(s), int(r.width()), icc, lv.key() if lv is not None else None)
        if not self._mm_cache or self._mm_cache[0] != key:
            dpr = self.devicePixelRatioF()
            thumb, reg = v.tile_item.thumb(icc, s), QRectF(*s.content_rect())
            kx, ky = thumb.width() / s.width, thumb.height() / s.height
            crop = thumb.copy(QRectF(reg.x() * kx, reg.y() * ky, reg.width() * kx, reg.height() * ky).toRect())
            pm = crop.scaled(int(r.width() * dpr), int(r.height() * dpr), Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
            pm.setDevicePixelRatio(dpr)
            self._mm_cache = (key, pm)
        return self._mm_cache[1]

    def _overview_to_slide(self, pos):
        r, reg = self.overview_rect(), QRectF(*self.slide.content_rect())
        return QPointF(reg.x() + min(max((pos.x() - r.x()) / r.width(), 0), 1) * reg.width(),
                       reg.y() + min(max((pos.y() - r.y()) / r.height(), 0), 1) * reg.height())

    # ---- drawing
    def paintEvent(self, e):
        v = self.viewer
        g = v.link
        if g is None:
            return
        from .viewer import OVERVIEW_PAD, RADIUS, draw_crosshair
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        t = self.transform()
        s = self.slide
        if t is not None and v.annotations.isVisible():
            self._draw_annotations(p, t)
        if t is not None and g.cursor is not None and g.cursor[0] != self.k:
            draw_crosshair(p, t.map(g.map_point(g.cursor[0], self.k, g.cursor[1])))
        if self.k == linked.bottom_left(len(g.slides)) and t is not None:
            v._draw_scalebar(p, h, s.mpp, linked.scale_of(t))
        if v.show_label:
            v.draw_label_at(p, s)
        r = self.overview_rect()
        if r is not None:
            frame = r.adjusted(-OVERVIEW_PAD, -OVERVIEW_PAD, OVERVIEW_PAD, OVERVIEW_PAD)
            clip = QPainterPath()
            clip.addRoundedRect(r, RADIUS - 4 - OVERVIEW_PAD, RADIUS - 4 - OVERVIEW_PAD)

            def base(q):
                v._shadow(q, frame, RADIUS - 4)
                q.setPen(QPen(QColor(theme.GLASS_EDGE), 1))
                q.setBrush(QColor(theme.HUD_BG))
                q.drawRoundedRect(frame, RADIUS - 4, RADIUS - 4)
                q.setClipPath(clip)
                q.drawPixmap(r.topLeft(), self._overview_pixmap(r))
            icc = v.tile_item.icc and s.has_icc()
            lv = v.tile_item.levels
            v._blit_cached(p, ("overview", id(s), icc, lv.key() if lv is not None else None, round(r.width())),
                           frame, base)
            if t is not None:                          # what the pane shows, on the overview (turned with it)
                inv, ok = t.inverted()
                reg = QRectF(*s.content_rect())
                if ok and reg.width() > 0:
                    k = r.width() / reg.width()
                    poly = QPolygonF([QPointF(r.x() + (q.x() - reg.x()) * k, r.y() + (q.y() - reg.y()) * k)
                                      for q in (inv.map(QPointF(x, y)) for x, y in ((0, 0), (w, 0), (w, h), (0, h)))])
                    if not poly.boundingRect().contains(r):
                        p.save()
                        p.setClipPath(clip)
                        p.setPen(QPen(QColor(theme.ACCENT_BRIGHT), 1.5))
                        tint = QColor(theme.ACCENT_BRIGHT)
                        tint.setAlpha(36)
                        p.setBrush(tint)
                        p.drawPolygon(poly)
                        p.restore()
        draw_pane_caption(p, w, s.name, self.k == 0)
        # where it meets other panes: a thin dark line on its inner edges
        p.setRenderHint(QPainter.Antialiasing, False)
        line = QColor(theme.CANVAS)
        W, H = v.width(), v.height()
        if self.x() > 0:
            p.fillRect(0, 0, 2, h, line)
        if self.x() + w < W:
            p.fillRect(w - 2, 0, 2, h, line)
        if self.y() > 0:
            p.fillRect(0, 0, w, 2, line)
        if self.y() + h < H:
            p.fillRect(0, h - 2, w, 2, line)
        p.end()

    def _draw_annotations(self, painter, transform):
        from .annotation_item import geom_path
        provider = getattr(self.viewer, "pane_annotations", None)
        doc = provider(self.slide) if provider is not None else None
        if doc is None:
            return
        cache = {}
        painter.save()
        painter.setTransform(transform)
        painter.setBrush(Qt.NoBrush)
        for layer in doc.layers:
            if not layer.shown:
                continue
            ident = id(layer), layer.version
            paths = self._anno_paths.get(ident)
            if paths is None:
                paths = [geom_path(a.geom) for a in layer.annos]
            cache[ident] = paths
            pen = QPen(QColor(layer.color), 1.5)
            pen.setCosmetic(True)
            painter.setPen(pen)
            for path in paths:
                painter.drawPath(path)
        painter.restore()
        self._anno_paths = cache

    # ---- mouse
    def mousePressEvent(self, e):
        if e.button() != Qt.LeftButton:
            return
        r = self.overview_rect()
        on_ov = r is not None and r.adjusted(-4, -4, 4, 4).contains(e.position())
        self._press = (e.position(), e.position(), on_ov)
        if on_ov:
            self._centre_on(self._overview_to_slide(e.position()))
        else:
            self.setCursor(QCursor(Qt.ClosedHandCursor))

    def mouseMoveEvent(self, e):
        pos = e.position()
        t = self.transform()
        if t is not None:
            inv, ok = t.inverted()
            if ok:
                self.viewer.set_link_cursor(self.k, inv.map(pos))
        if self._press is None:
            return
        start, last, on_ov = self._press
        self._press = (start, pos, on_ov)
        if on_ov:
            self._centre_on(self._overview_to_slide(pos))
            return
        d = pos - last
        v = self.viewer
        h, vb = v.horizontalScrollBar(), v.verticalScrollBar()
        rest = getattr(self, "_rest", QPointF(0, 0)) + d
        dx, dy = round(rest.x()), round(rest.y())
        self._rest = QPointF(rest.x() - dx, rest.y() - dy)
        h.setValue(h.value() - dx)
        vb.setValue(vb.value() - dy)

    def mouseReleaseEvent(self, e):
        if e.button() != Qt.LeftButton or self._press is None:
            return
        start, _last, on_ov = self._press
        self._press = None
        self._rest = QPointF(0, 0)
        self.setCursor(QCursor(Qt.OpenHandCursor))
        if not on_ov and (e.position() - start).manhattanLength() < CLICK_PX:
            self.viewer.paneActivated.emit(self.slide)

    def leaveEvent(self, e):
        g = self.viewer.link
        if g is not None and g.cursor is not None and g.cursor[0] == self.k:
            self.viewer.set_link_cursor(self.k, None)

    def wheelEvent(self, e):
        """Zoom every pane at the tissue under the pointer: the active view zooms at the same tissue."""
        v = self.viewer
        g = v.link
        t = self.transform()
        if g is None or t is None:
            return
        inv, ok = t.inverted()
        if not ok:
            return
        at = v.mapFromScene(g.map_point(self.k, g.active, inv.map(e.position())))
        v.wheelEvent(QWheelEvent(QPointF(at), e.globalPosition(), e.pixelDelta(), e.angleDelta(), e.buttons(),
                                 e.modifiers(), e.phase(), e.inverted()))

    def _centre_on(self, slide_point):
        v = self.viewer
        g = v.link
        v.centerOn(g.map_point(self.k, g.active, slide_point))
        v.viewport().update()
