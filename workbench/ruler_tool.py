"""The ruler tool in the viewer: drag a line, read its length; measurements stay on the slide.

RulerTool is a mixin: SlideViewer inherits from it, so these methods use the viewer's own state (its transform,
annotations document, tool). A measurement is a straight line between two points (annotations.Ruler), kept with
the slide's annotations document (saved in the same database, one undo step per change) but not in any label
layer, so it never takes part in a mask or in training.

How it works, like the other tools: drag to measure (Shift snaps to 15 degree steps); with the ruler tool picked, drag
a measurement's end to adjust it, its middle to move it, Delete to remove the selected ones. The Select and Lasso
tools pick them too (a click on the line or its label, a loop around it, Ctrl+A), and a drag moves the selected ones.
Measurements show whenever annotations are shown."""

import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QMenu
import shapely

from . import annotations as anno, sessionlog, theme

GRAB_PX = 8              # a press this close (screen px) to a measurement's end or line takes it
MIN_PX = 4               # a drag shorter than this (screen px) is a click: it picks, it doesn't measure
SNAP_DEG = 15            # Shift: the angle snaps to steps of this many degrees
TICK_PX = 5              # half the length of the tick across each end
PICKS = ("select", "lasso", "ruler")     # the tools under which measurements can be selected


def format_length(um, px):
    """A length for reading: µm up to a millimeter, then mm; pixels when the slide has no pixel size.
    About three significant figures (12.3 µm, 456 µm, 1.23 mm, 12.3 mm, 123 mm)."""
    if um is None:
        return f"{px:,.0f} px"
    if um >= 1000:
        v, unit = um / 1000.0, "mm"
    else:
        v, unit = um, "µm"
    digits = 0 if v >= 99.5 else 1 if v >= 9.95 else 2
    return f"{v:,.{digits}f} {unit}"


def _dist_to_segment(p, a, b):
    """Distance from point p to the segment a-b (all QPointF), and 0..1 along it."""
    dx, dy = b.x() - a.x(), b.y() - a.y()
    n = dx * dx + dy * dy
    t = 0.0 if n == 0 else max(0.0, min(1.0, ((p.x() - a.x()) * dx + (p.y() - a.y()) * dy) / n))
    return math.hypot(p.x() - (a.x() + t * dx), p.y() - (a.y() + t * dy)), t


def _snap(a, b):
    """b moved so the line a-b has an angle in whole steps of SNAP_DEG, the same length."""
    dx, dy = b.x() - a.x(), b.y() - a.y()
    r = math.hypot(dx, dy)
    if r == 0:
        return b
    step = math.radians(SNAP_DEG)
    ang = round(math.atan2(dy, dx) / step) * step
    return QPointF(a.x() + r * math.cos(ang), a.y() + r * math.sin(ang))


class RulerTool:
    def _init_rulers(self):
        self._ruler = None            # what is being dragged: {"mode": "new" | "end" | "move", ...}
        self._ruler_sel = []          # the selected measurements (the Ruler objects themselves)
        self._ruler_hover = None      # the measurement under the pointer: (index, "a" | "b" | "line")

    # ----- reading the document -------------------------------------------------
    def _rulers(self):
        doc = self.annotations.doc
        return doc.rulers if doc is not None else []

    def _ruler_text(self, r):
        doc = self.annotations.doc
        return format_length(doc.length_um(r) if doc is not None else None, r.length)

    def selected_rulers(self):
        """The selected measurements (none while they are hidden or another kind of tool is picked)."""
        if self._tool not in PICKS or not self.annotations.isVisible():
            return []
        sel = {id(r) for r in self._ruler_sel}
        return [r for r in self._rulers() if id(r) in sel]

    def select_rulers(self, rulers, mode="replace"):
        """Select measurements: "replace", "add", "toggle" or "remove" (as for shapes)."""
        new = {id(r) for r in rulers}
        cur = {id(r) for r in self._ruler_sel}
        ids = new if mode == "replace" else cur | new if mode == "add" else cur ^ new if mode == "toggle" else cur - new
        self._ruler_sel = [r for r in self._rulers() if id(r) in ids]
        self.viewport().update()

    def clear_ruler_selection(self):
        if self._ruler_sel:
            self._ruler_sel = []
            self.viewport().update()

    def ruler_at(self, x, y):
        """The measurement under a slide point, for the Select tool: (Ruler, whether its label was hit), or
        None."""
        if not self.annotations.isVisible():
            return None
        hit = self._ruler_hit(self.viewportTransform().map(QPointF(x, y)))
        return None if hit is None else (self._rulers()[hit[0]], hit[1] == "label")

    def rulers_in(self, loop):
        """The measurements a lasso loop (shapely, slide px) touches: their line or their label."""
        if not self.annotations.isVisible():
            return []
        vt, back = self.viewportTransform(), self.viewportTransform().inverted()[0]
        shapely.prepare(loop)
        got = []
        for r in self._rulers():
            box = back.mapRect(self._ruler_label_box(vt.map(QPointF(r.x0, r.y0)), vt.map(QPointF(r.x1, r.y1)),
                                                     self._ruler_text(r)))
            if (loop.intersects(shapely.LineString([(r.x0, r.y0), (r.x1, r.y1)]))
                    or loop.intersects(shapely.box(box.left(), box.top(), box.right(), box.bottom()))):
                got.append(r)
        return got

    def move_rulers(self, rulers, dx, dy, join=None):
        """Move measurements by (dx, dy) slide pixels, keeping them selected. `join`: the label of one undo
        step to share with the edit just made (shapes moved with them)."""
        ids = {id(r) for r in rulers}
        doc = self.annotations.doc
        moved = {id(r): anno.Ruler(r.x0 + dx, r.y0 + dy, r.x1 + dx, r.y1 + dy) for r in doc.rulers if id(r) in ids}
        doc.set_rulers([moved.get(id(r), r) for r in doc.rulers],
                       join or ("move measurement" if len(moved) == 1 else f"move {len(moved)} measurements"),
                       join=join is not None)
        self._ruler_sel = list(moved.values())
        self.viewport().update()

    def _ruler_hit(self, pos):
        """The measurement under a viewport point: (index, part), part "a" or "b" for an end, "line" for its
        length, "label" for its text box. Ends win over the line; of several, the one drawn last (on top)."""
        vt = self.viewportTransform()
        p = QPointF(pos)
        for i in range(len(self._rulers()) - 1, -1, -1):
            r = self._rulers()[i]
            a, b = vt.map(QPointF(r.x0, r.y0)), vt.map(QPointF(r.x1, r.y1))
            if math.hypot(p.x() - b.x(), p.y() - b.y()) <= GRAB_PX:
                return i, "b"
            if math.hypot(p.x() - a.x(), p.y() - a.y()) <= GRAB_PX:
                return i, "a"
            if _dist_to_segment(p, a, b)[0] <= GRAB_PX - 2:
                return i, "line"
            if self._ruler_label_box(a, b, self._ruler_text(r)).contains(p):
                return i, "label"
        return None

    # ----- mouse ------------------------------------------------------------------
    def _ruler_press(self, pos, mods):
        sp = self._to_scene(pos)
        hit = self._ruler_hit(pos)
        if hit is not None:
            i, part = hit
            r = self._rulers()[i]
            self._ruler_sel = [r]
            if part in ("line", "label"):
                self._ruler = {"mode": "move", "i": i, "from": sp, "r": r, "cur": r}
            else:                                   # the other end stays where it is
                fixed = QPointF(r.x1, r.y1) if part == "a" else QPointF(r.x0, r.y0)
                self._ruler = {"mode": "end", "i": i, "part": part, "fixed": fixed, "r": r, "cur": r}
        else:
            self._ruler_sel = []
            self._ruler = {"mode": "new", "a": sp, "cur": anno.Ruler(sp.x(), sp.y(), sp.x(), sp.y()),
                           "start": QPointF(pos)}
        self.viewport().update()

    def _ruler_move(self, pos, mods):
        d = self._ruler
        sp = self._to_scene(pos)
        snap = bool(mods & Qt.ShiftModifier)
        if d["mode"] == "new":
            b = _snap(d["a"], sp) if snap else sp
            d["cur"] = anno.Ruler(d["a"].x(), d["a"].y(), b.x(), b.y())
        elif d["mode"] == "end":
            fixed = d["fixed"]
            b = _snap(fixed, sp) if snap else sp
            d["cur"] = (anno.Ruler(b.x(), b.y(), fixed.x(), fixed.y()) if d["part"] == "a"
                        else anno.Ruler(fixed.x(), fixed.y(), b.x(), b.y()))
        else:
            dx, dy = sp.x() - d["from"].x(), sp.y() - d["from"].y()
            r = d["r"]
            d["cur"] = anno.Ruler(r.x0 + dx, r.y0 + dy, r.x1 + dx, r.y1 + dy)
        self.viewport().update()

    def _ruler_release(self, pos, mods):
        self._ruler_move(pos, mods)
        d, self._ruler = self._ruler, None
        doc = self.annotations.doc
        self.viewport().update()
        if doc is None:
            return
        cur = d["cur"]
        k = self.transform().m11()
        if d["mode"] == "new":
            if cur.length * k < MIN_PX:             # a click on nothing: nothing measured
                return
            doc.set_rulers(doc.rulers + [cur], "measure")
            self._ruler_sel = [cur]
            sessionlog.log("ruler", f"{self._ruler_text(cur)}")
        elif d["mode"] == "end" and cur.length * k >= MIN_PX:
            doc.set_rulers([cur if j == d["i"] else r for j, r in enumerate(doc.rulers)], "adjust measurement")
            self._ruler_sel = [cur]
        elif d["mode"] == "move" and (cur.x0 != d["r"].x0 or cur.y0 != d["r"].y0):
            doc.set_rulers([cur if j == d["i"] else r for j, r in enumerate(doc.rulers)], "move measurement")
            self._ruler_sel = [cur]

    def _ruler_hover_at(self, pos):
        """Track which measurement the pointer is over (the ruler tool, no button): its look and pointer follow."""
        hit = self._ruler_hit(pos)
        if hit != self._ruler_hover:
            self._ruler_hover = hit
            self.viewport().update()

    def delete_ruler(self, *_, join=None):
        """Delete the selected measurements: how many there were. `join`: as for move_rulers."""
        doc, gone = self.annotations.doc, self.selected_rulers()
        if doc is None or not gone:
            return 0
        ids = {id(r) for r in gone}
        doc.set_rulers([r for r in doc.rulers if id(r) not in ids],
                       join or ("delete measurement" if len(gone) == 1 else f"delete {len(gone)} measurements"),
                       join=join is not None)
        self._ruler_sel, self._ruler_hover = [], None
        self.viewport().update()
        return len(gone)

    def cancel_ruler(self):
        """Escape: drop the measurement being dragged, else let go of the selected one. True if it did something."""
        if self._ruler is not None:
            self._ruler = None
        elif self._ruler_sel:
            self._ruler_sel = []
        else:
            return False
        self.viewport().update()
        return True

    def ruler_menu(self, global_pos, pos):
        """Right-click on a measurement: delete it (or all the selected ones, if it is one of them). False when
        there is none there."""
        hit = self._ruler_hit(pos)
        if hit is None or self.annotations.doc is None or not self.annotations.isVisible():
            return False
        r = self._rulers()[hit[0]]
        if not any(x is r for x in self._ruler_sel):
            if self._tool != "ruler":
                self.selectionCleared.emit()
            self.select_rulers([r])
        n = len(self.selected_rulers())
        m = QMenu(self)
        m.addAction(("Delete measurement" if n == 1 else f"Delete {n} measurements") + "\tDel", self.delete_ruler)
        m.exec(global_pos)
        return True

    # ----- drawing ------------------------------------------------------------------
    def _draw_rulers(self, painter):
        doc = self.annotations.doc
        shown = self.annotations.isVisible()
        live = self._ruler["cur"] if self._ruler is not None and self._ruler["mode"] == "new" else None
        edited = self._ruler["i"] if self._ruler is not None and self._ruler["mode"] != "new" else None
        if doc is None or not (shown or live is not None):
            return
        vt = self.viewportTransform()
        on = self._tool == "ruler"
        sel = {id(r) for r in self.selected_rulers()}
        moving = self.annotations.drag_offset if self._drag and self._drag[0] == "shapes" else None
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing)
        if shown:
            for i, r in enumerate(doc.rulers):
                chosen = id(r) in sel
                if i == edited:
                    r, chosen = self._ruler["cur"], True
                elif chosen and moving is not None:
                    r = anno.Ruler(r.x0 + moving.x(), r.y0 + moving.y(), r.x1 + moving.x(), r.y1 + moving.y())
                self._draw_ruler(painter, vt, r, selected=chosen,
                                 hovered=on and self._ruler_hover is not None and self._ruler_hover[0] == i,
                                 handles=on)
        if live is not None:
            self._draw_ruler(painter, vt, live, selected=True, hovered=False, handles=False)
        painter.restore()

    def _draw_ruler(self, painter, vt, r, selected, hovered, handles):
        a, b = vt.map(QPointF(r.x0, r.y0)), vt.map(QPointF(r.x1, r.y1))
        line = QPainterPath(a)
        line.lineTo(b)
        n = math.hypot(b.x() - a.x(), b.y() - a.y())
        ux, uy = ((b.x() - a.x()) / n, (b.y() - a.y()) / n) if n > 0 else (1.0, 0.0)
        tick = QPointF(-uy * TICK_PX, ux * TICK_PX)          # across the line, at each end
        for p in (a, b):
            line.moveTo(p - tick)
            line.lineTo(p + tick)
        bright = QColor(theme.SLIDE_SELECT) if selected else QColor(255, 255, 255, 245 if hovered else 225)
        for col, w in ((QColor(0, 0, 0, 170), 4.2), (bright, 1.8)):    # a dark edge under the light line
            painter.setPen(QPen(col, w, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            painter.setBrush(Qt.NoBrush)
            painter.drawPath(line)
        if handles and (selected or hovered):
            for p in (a, b):
                painter.setPen(QPen(QColor(0, 0, 0, 200), 1.2))
                painter.setBrush(bright)
                painter.drawEllipse(p, 4.5, 4.5)
        self._draw_ruler_label(painter, a, b, self._ruler_text(r), bright if selected else None)

    def _ruler_font(self):
        f = QFont(self.viewport().font())
        f.setPixelSize(12)
        f.setBold(True)
        return f

    def _ruler_label_box(self, a, b, text):
        """Where a measurement's label sits (viewport px): beside the line's middle, on the side away from the
        line's tilt so it doesn't sit on it, and kept in view."""
        fm = QFontMetricsF(self._ruler_font())
        w, h = fm.horizontalAdvance(text) + 14, fm.height() + 4
        mid = QPointF((a.x() + b.x()) / 2, (a.y() + b.y()) / 2)
        dx, dy = b.x() - a.x(), b.y() - a.y()
        n = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / n, dx / n                             # a normal to the line
        if ny > 0:                                           # the one that points up the screen
            nx, ny = -nx, -ny
        gap = 8 + (abs(nx) * w / 2 + abs(ny) * h / 2)        # clear of the line whatever its angle
        c = QPointF(mid.x() + nx * gap, mid.y() + ny * gap)
        box = QRectF(c.x() - w / 2, c.y() - h / 2, w, h)
        vp = QRectF(self.viewport().rect()).adjusted(4, 4, -4, -4)     # stay in view
        box.moveLeft(max(vp.left(), min(box.left(), vp.right() - w)))
        box.moveTop(max(vp.top(), min(box.top(), vp.bottom() - h)))
        return box

    def _draw_ruler_label(self, painter, a, b, text, border):
        """The length in a small dark pill (always upright)."""
        box = self._ruler_label_box(a, b, text)
        painter.setFont(self._ruler_font())
        painter.setPen(QPen(border, 1.2) if border is not None else Qt.NoPen)
        painter.setBrush(QColor(12, 12, 15, 215))
        painter.drawRoundedRect(box, 5, 5)
        painter.setPen(QColor(theme.SLIDE_TEXT))
        painter.drawText(box, Qt.AlignCenter, text)
