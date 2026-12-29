"""Hiding the side panels for a bigger viewer: a round button on each panel's inner edge.

Each side panel (the database on the left, the tool panel on the right) has a small round button halfway down
the edge where it meets the viewer, centered in the narrow gap between the panel and the viewer's floating
toolbar. At rest it is plain gray (no arrow) and tucked behind both, so only a gray sliver shows in the gap;
when the pointer touches the sliver the whole button comes to the front, drawn like the floating toolbars (their
fill, a brighter edge and arrow), its arrow pointing the way the panel will go. A click hides the panel; in its
place stays a slim rail in the panel's color, with the same button in the gap, now pointing back, so it is always
clear where the panel went and how to bring it back. View > Database panel (Ctrl+[) and Tools panel (Ctrl+]) do the
same; whether each panel is hidden is remembered between sessions."""
from PySide6.QtCore import QEasingCurve, QEvent, QObject, QPointF, QRect, QRectF, Qt, QVariantAnimation
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QRegion
from PySide6.QtWidgets import QFrame, QWidget

from . import motion, sessionlog, theme

SIZE = 29            # the button's diameter (px)
RAIL = 24            # a hidden panel's rail width (px)


def blend(a, b, t):
    a, b = QColor(a), QColor(b)
    return QColor(round(a.red() + (b.red() - a.red()) * t), round(a.green() + (b.green() - a.green()) * t),
                  round(a.blue() + (b.blue() - a.blue()) * t))


class EdgeButton(QWidget):
    """The round button: an arrow pointing left or right. At rest only a strip of it shows (`set_strip`, the gap
    between panel and toolbar, as if it sat behind both); under the pointer all of it."""

    def __init__(self, parent, on_click):
        super().__init__(parent)
        self.setFixedSize(SIZE, SIZE)
        self.setCursor(Qt.PointingHandCursor)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.pointing_left = True
        self.strip = None                            # (x, width) in the button's own pixels, or None: all of it
        self.front = False                           # the pointer is on it: whole, in front
        self._on_click = on_click
        self._hover = 0.0
        self._anim = QVariantAnimation(self)
        self._anim.setDuration(motion.FAST)
        self._anim.setEasingCurve(QEasingCurve.OutCubic)
        self._anim.valueChanged.connect(self._set_hover)

    def _set_hover(self, v):
        self._hover = float(v)
        self.update()

    def _fade_to(self, v):
        self._anim.stop()
        self._anim.setStartValue(self._hover)
        self._anim.setEndValue(v)
        self._anim.start()

    def set_strip(self, x, width):
        self.strip = (x, width)
        self._clip()

    def _clip(self):
        if self.front or self.strip is None:
            self.clearMask()
        else:
            x, w = self.strip
            self.setMask(QRegion(QRect(x, 0, w, SIZE)) & QRegion(self.rect(), QRegion.Ellipse))

    def enterEvent(self, e):
        self.front = True
        self._clip()
        self.raise_()
        self._fade_to(1.0)
        super().enterEvent(e)

    def leaveEvent(self, e):
        self.front = False
        self._clip()
        self._fade_to(0.0)
        super().leaveEvent(e)

    def mousePressEvent(self, e):
        e.accept()

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.LeftButton and self.rect().contains(e.position().toPoint()):
            self._on_click()
        e.accept()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        t = self._hover
        p.setPen(QPen(blend(theme.REST_FILL, theme.TEXT_FAINT, t), 1))
        p.setBrush(blend(theme.REST_FILL, theme.BG_HOVER, t))
        p.drawEllipse(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5))
        # a small solid arrow, nudged a little towards its point so it looks centered
        c = QPointF(SIZE / 2, SIZE / 2)
        w, h = 6.0, 10.0
        d = -1 if self.pointing_left else 1
        tip = QPointF(c.x() + d * (w / 2 + 0.5), c.y())
        back = c.x() - d * (w / 2 - 0.5)
        path = QPainterPath(tip)
        path.lineTo(back, c.y() - h / 2)
        path.lineTo(back, c.y() + h / 2)
        path.closeSubpath()
        p.setPen(Qt.NoPen)
        p.setBrush(blend(theme.REST_FILL, theme.TEXT, t))      # no arrow at rest (plain gray): it fades in with the hover
        p.drawPath(path)
        p.end()


class PanelToggle(QObject):
    """One side panel's hide / show: its rail, its button (kept on the panel's inner edge) and its menu action."""

    def __init__(self, root, panel, rail, side, name, shortcut, viewer, settings_key):
        super().__init__(root)
        self.root, self.panel, self.rail, self.side = root, panel, rail, side
        self.name, self.shortcut, self.viewer, self.key = name, shortcut, viewer, settings_key
        self.splitter = None
        self.saved_sizes = None
        self.action = None
        self.on_change = None                        # the main window: realign what follows the viewer's edge
        self.button = EdgeButton(root, self.toggle)
        for w in (panel, rail, viewer):
            w.installEventFilter(self)

    # ---- state
    def hidden(self):
        return self.panel.isHidden()                 # (hidden by us; true before the window first shows too)

    def toggle(self):
        self.set_hidden(not self.hidden())

    def set_hidden(self, hide, remember=True):
        if hide == self.hidden():
            self.place()
            return
        sp = self.splitter
        if hide:
            if sp is not None:
                self.saved_sizes = sp.sizes()
            self.panel.hide()
            self.rail.show()
        else:
            self.rail.hide()
            self.panel.show()
            if sp is not None and self.saved_sizes:
                sp.setSizes(self.saved_sizes)
        if self.action is not None and self.action.isChecked() == hide:
            self.action.blockSignals(True)
            self.action.setChecked(not hide)
            self.action.blockSignals(False)
        if remember:
            from .dialogs import settings
            settings().setValue(self.key, bool(hide))
            sessionlog.log("view", f"{self.name} {'hidden' if hide else 'shown'}")
        self.place()
        if self.on_change is not None:
            from PySide6.QtCore import QTimer
            QTimer.singleShot(0, self.on_change)

    def restore(self):
        """Hide the panel again if it was hidden when DIVA last closed."""
        from .dialogs import settings
        v = settings().value(self.key, False)
        self.set_hidden(v in (True, "true", "1", 1), remember=False)

    # ---- the button
    def tooltip(self):
        return f"{'Show' if self.hidden() else 'Hide'} {self.name.lower()}\n{self.shortcut}"

    def place(self):
        """The button centered in the gap between the panel (or its rail when hidden) and the viewer's side toolbar,
        halfway down the viewer; only the part in the gap shows until the pointer is on it."""
        from .viewer import MARGIN                   # the toolbars sit this far inside the viewer's edge
        edge_w = self.rail if self.hidden() else self.panel
        if not edge_w.isVisible() or not self.viewer.isVisible():
            self.button.hide()
            return
        g = edge_w.geometry()
        top_left = edge_w.parentWidget().mapTo(self.root, g.topLeft())
        v = self.viewer.mapTo(self.root, self.viewer.rect().topLeft())
        y = v.y() + (self.viewer.height() - SIZE) // 2
        if self.side == "left":                      # gap: from the panel's edge to the toolbar's
            g0, g1 = top_left.x() + g.width(), v.x() + MARGIN
        else:
            g0, g1 = v.x() + self.viewer.width() - MARGIN, top_left.x()
        width = max(g1 - g0, 1)
        x = g0 - (SIZE - width) // 2
        self.button.pointing_left = (self.side == "left") != self.hidden()
        self.button.setToolTip(self.tooltip())
        self.button.move(x, y)
        self.button.set_strip(g0 - x, width)
        self.button.show()
        self.button.raise_()
        self.button.update()

    def eventFilter(self, obj, ev):
        if ev.type() in (QEvent.Resize, QEvent.Move, QEvent.Show, QEvent.Hide):
            self.place()
        return False


def rail(side):
    """A hidden panel's slim stand-in: the panel's color, a hairline on its inner edge."""
    f = QFrame()
    f.setObjectName("panelRail")
    f.setFixedWidth(RAIL)
    edge = "right" if side == "left" else "left"                 # the splitter's hairline, as when shown
    theme.styled(f, f"#panelRail {{ background: @BG_PANEL; border-{edge}: 1px solid @BORDER; }}")
    f.hide()
    return f
