"""Motion: small, quick animations that make the interface feel finished.

- AnimatedTabBar: a connected tab outline that slides to the selected tab.
- FadeToolButton: hover backgrounds fade in and out instead of snapping.
- fade_in: fades a widget in (used for the viewer's floating toolbars).
- install_autohide: scrollbars stay hidden until you hover or scroll.
"""
from PySide6.QtCore import (QEasingCurve, QEvent, QObject, QPropertyAnimation, QSize,
                            QRectF, Qt, QTimer, QVariantAnimation)
from PySide6.QtGui import QColor, QCursor, QFont, QFontMetrics, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (QAbstractScrollArea, QGraphicsOpacityEffect,
                               QGraphicsView, QTabBar, QToolButton)

from . import theme

FAST = 120     # ms, hover fades
NORMAL = 200   # ms, slides, fades, zooms


class AnimatedTabBar(QTabBar):
    """Tab bar whose selected tab is a plum outline joined to the line under the tabs; it slides to a new one."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._rect = QRectF()
        self._shown = -1          # the tab the outline currently belongs to
        self._anim = QVariantAnimation(self)
        self._anim.setDuration(NORMAL)
        self._anim.setEasingCurve(QEasingCurve.OutCubic)
        self._anim.valueChanged.connect(self._step)
        self.currentChanged.connect(self._slide)

    # ---- even spacing: every label gets the same padding, so the gaps between words are equal
    def _text_w(self, i):
        f = QFont(self.font())
        f.setWeight(QFont.Medium)          # the tabs are styled at weight 500
        return QFontMetrics(f).horizontalAdvance(self.tabText(i))

    def tabSizeHint(self, i):
        hint = super().tabSizeHint(i)
        n = self.count()
        if n == 0 or self.width() <= 0:
            return hint
        widths = [self._text_w(k) for k in range(n)]
        extra = max(16, (self.width() - sum(widths)) / n)
        # hand out rounding leftovers to the first tabs so the row fills the bar exactly
        base = [int(widths[k] + extra) for k in range(n)]
        left = self.width() - sum(base)
        return QSize(base[i] + (1 if 0 <= i < left else 0), hint.height())

    def minimumTabSizeHint(self, i):
        return QSize(self._text_w(i) + 16, super().minimumTabSizeHint(i).height())

    def _target(self, i):
        """The outline: the label's width plus some room, centered on the label, down to the bar's bottom."""
        r = self.tabRect(i)
        w = min(self._text_w(i) + 24, r.width() - 2)
        return QRectF(r.center().x() - w / 2 + 0.5, r.top() + 7, w, r.height() - 7)

    def _step(self, rect):
        self._rect = rect
        self.update()

    def _slide(self, i):
        if i < 0:
            return
        self._shown = i
        if self._rect.isNull() or not self.isVisible():
            self._rect = self._target(i)
            self.update()
            return
        self._anim.stop()
        self._anim.setStartValue(self._rect)
        self._anim.setEndValue(self._target(i))
        self._anim.start()

    def _relayout(self):
        """Tabs moved or resized: keep the outline on the current tab without cutting a slide short."""
        if self.currentIndex() < 0 or self.currentIndex() != self._shown:
            return   # a tab switch is about to animate; don't jump ahead of it
        if self._anim.state() == QVariantAnimation.Running:
            self._anim.setEndValue(self._target(self.currentIndex()))
        else:
            self._rect = self._target(self.currentIndex())

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if e.oldSize().width() != e.size().width():
            self.setIconSize(self.iconSize())    # makes Qt re-ask tabSizeHint for the new width
        self._relayout()

    def tabLayoutChange(self):
        super().tabLayoutChange()
        self._relayout()

    def paintEvent(self, e):
        if not self._rect.isNull():               # under the labels, which the style draws after
            p = QPainter(self)
            p.setRenderHint(QPainter.Antialiasing)
            y = self.height() - 0.5               # the line under the tabs
            r = self._rect
            x0, x1, top, k = round(r.left()) + 0.5, round(r.right()) - 0.5, r.top() + 0.5, 7
            edge = QPainterPath()                 # line, up and over the tab, line: one stroke, open underneath
            edge.moveTo(0, y)
            edge.lineTo(x0, y)
            edge.lineTo(x0, top + k)
            edge.quadTo(x0, top, x0 + k, top)
            edge.lineTo(x1 - k, top)
            edge.quadTo(x1, top, x1, top + k)
            edge.lineTo(x1, y)
            edge.lineTo(self.width(), y)
            fill = QPainterPath()
            fill.moveTo(x0, self.height())
            fill.lineTo(x0, top + k)
            fill.quadTo(x0, top, x0 + k, top)
            fill.lineTo(x1 - k, top)
            fill.quadTo(x1, top, x1, top + k)
            fill.lineTo(x1, self.height())
            fill.closeSubpath()
            p.fillPath(fill, QColor(theme.TAB_FILL))
            p.strokePath(edge, QPen(QColor(theme.TAB_LINE), 1))
            i = self.tabAt(self.mapFromGlobal(QCursor.pos())) if self.underMouse() else -1
            if i >= 0 and i != self.currentIndex():      # another tab under the pointer
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(theme.BG_HOVER))
                p.drawRoundedRect(self._target(i).adjusted(2, 2, -2, -5), 6, 6)
            p.end()
        super().paintEvent(e)


class FadeToolButton(QToolButton):
    """Tool button whose hover background fades in and out."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._hover = 0.0
        self._anim = QVariantAnimation(self)
        self._anim.setDuration(FAST)
        self._anim.setEasingCurve(QEasingCurve.OutCubic)
        self._anim.valueChanged.connect(self._set_hover)
        self.inert = False         # shows, keeps its tooltip and right-click menu, but no hover and no clicks
        self.on_press = False      # acts as soon as the left button goes down (see mousePressEvent)

    def set_inert(self, inert):
        self.inert = inert
        if inert and self._hover > 0:
            self._anim.stop()
            self._set_hover(0.0)

    def mousePressEvent(self, e):
        if self.inert and e.button() == Qt.LeftButton:
            e.accept()
            return
        # A touchpad tap reports its release late, and as a drag off the button if the finger is back on the pad
        # by then: waiting for the release loses the click. Harmless actions (tools, zoom) act on the press.
        if self.on_press and e.button() == Qt.LeftButton and self.hitButton(e.position().toPoint()):
            e.accept()
            self.click()
            return
        super().mousePressEvent(e)

    def mouseReleaseEvent(self, e):
        if (self.inert or self.on_press) and e.button() == Qt.LeftButton:
            e.accept()
            return
        super().mouseReleaseEvent(e)

    def mouseDoubleClickEvent(self, e):
        if self.inert and e.button() == Qt.LeftButton:
            e.accept()
            return
        super().mouseDoubleClickEvent(e)

    def _set_hover(self, v):
        self._hover = v
        self.update()

    def _fade_to(self, v):
        self._anim.stop()
        self._anim.setStartValue(self._hover)
        self._anim.setEndValue(v)
        self._anim.start()

    def enterEvent(self, e):
        if not self.inert:
            self._fade_to(1.0)
        super().enterEvent(e)

    def leaveEvent(self, e):
        self._fade_to(0.0)
        super().leaveEvent(e)

    def paintEvent(self, e):
        if self._hover > 0.01 and not self.isChecked():
            p = QPainter(self)
            p.setRenderHint(QPainter.Antialiasing)
            c = QColor(theme.BG_HOVER)
            c.setAlphaF(self._hover)
            p.setPen(Qt.NoPen)
            p.setBrush(c)
            p.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 6, 6)
            p.end()
        super().paintEvent(e)


def fade_in(widget, duration=NORMAL):
    """Fade a widget from transparent to opaque, then drop the effect (it costs repaint time)."""
    effect = QGraphicsOpacityEffect(widget)
    effect.setOpacity(0.0)
    widget.setGraphicsEffect(effect)
    anim = QPropertyAnimation(effect, b"opacity", widget)
    anim.setDuration(duration)
    anim.setStartValue(0.0)
    anim.setEndValue(1.0)
    anim.setEasingCurve(QEasingCurve.OutCubic)
    anim.finished.connect(lambda: widget.setGraphicsEffect(None))
    anim.start(QPropertyAnimation.DeleteWhenStopped)


class _AutoHide(QObject):
    """Shows an area's scrollbars while it is hovered or being scrolled."""

    def __init__(self, area):
        super().__init__(area)
        self.area = area
        self.bars = [area.verticalScrollBar(), area.horizontalScrollBar()]
        self.hovered = False
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(lambda: self._show(self.hovered))
        area.installEventFilter(self)
        for b in self.bars:
            b.valueChanged.connect(self._scrolled)
        self._show(False)

    def _show(self, on):
        for b in self.bars:
            if b.property("active") != on:
                b.setProperty("active", on)
                b.style().unpolish(b)
                b.style().polish(b)
                b.update()

    def _scrolled(self, *_):
        self._show(True)
        self.timer.start(900)

    def eventFilter(self, obj, ev):
        if ev.type() == QEvent.Enter:
            self.hovered = True
            self.timer.stop()
            self._show(True)
        elif ev.type() == QEvent.Leave:
            self.hovered = False
            self.timer.start(500)
        return False


def _in_combo(w):
    """A dropdown's own list (restyling its scrollbar as the pointer enters makes the list flicker)."""
    from PySide6.QtWidgets import QComboBox
    while w is not None:
        if isinstance(w, QComboBox):
            return True
        w = w.parent()
    return False


def install_autohide(root):
    """Give every scrolling list and panel under `root` auto-hiding scrollbars."""
    for area in root.findChildren(QAbstractScrollArea):
        if isinstance(area, QGraphicsView) or area.property("_autohide") or _in_combo(area):
            continue
        area.setProperty("_autohide", True)
        _AutoHide(area)
