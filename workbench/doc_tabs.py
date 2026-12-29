"""The slide tabs along the top of the viewer."""

from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, QTimer, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPen
from PySide6.QtWidgets import QFrame, QHBoxLayout, QScrollArea, QSizePolicy, QToolButton, QWidget

from . import icons, theme
from .widgets import HEADER_H, label


class DocTabStrip(QFrame):
    """The open-slide tabs above the viewer. Their row scrolls sideways (wheel, or the arrows shown only when they
    don't fit), so more tabs never widen the window."""
    STEP = 160

    def __init__(self):
        super().__init__()
        self.setObjectName("docTabs")
        self.setFixedHeight(HEADER_H)
        self.setMinimumWidth(0)
        h = QHBoxLayout(self)
        h.setContentsMargins(6, 0, 10, 0)
        h.setSpacing(0)
        self.left_btn, self.right_btn = (self._arrow("chevron_left", -1), self._arrow("chevron_right", 1))
        self.area = QScrollArea()
        self.area.setFrameShape(QFrame.NoFrame)
        self.area.setWidgetResizable(True)
        self.area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.area.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.area.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.area.setFixedHeight(HEADER_H)
        self.area.setStyleSheet("QScrollArea, QScrollArea > QWidget > QWidget { background: transparent; }")
        self.area.viewport().installEventFilter(self)
        inner = QWidget()
        self.row = QHBoxLayout(inner)            # app.py inserts the tabs here (before the empty label's stretch)
        self.row.setContentsMargins(0, 0, 0, 0)
        self.row.setSpacing(0)
        self.area.setWidget(inner)
        h.addWidget(self.left_btn)
        h.addWidget(self.area, 1)
        h.addWidget(self.right_btn)
        bar = self.area.horizontalScrollBar()
        bar.rangeChanged.connect(lambda *_: (self._arrows(), self._ensure()))
        bar.valueChanged.connect(lambda *_: self._arrows())
        self._want = None
        self._arrows()

    def _arrow(self, name, sign):
        b = QToolButton()
        b.setObjectName("tabClose")
        b.setIcon(icons.icon(name, 16, theme.TEXT_DIM, theme.TEXT))
        b.setIconSize(QSize(16, 16))
        b.setToolTip("Scroll tabs left" if sign < 0 else "Scroll tabs right")
        b.setAutoRepeat(True)
        b.clicked.connect(lambda: self.scroll_by(sign * self.STEP))
        return b

    def scroll_by(self, dx):
        bar = self.area.horizontalScrollBar()
        bar.setValue(bar.value() + dx)

    def _arrows(self):
        bar = self.area.horizontalScrollBar()
        over = bar.maximum() > 0
        self.left_btn.setVisible(over)
        self.right_btn.setVisible(over)
        self.left_btn.setEnabled(bar.value() > 0)
        self.right_btn.setEnabled(bar.value() < bar.maximum())

    def show_tab(self, tab):
        """Scroll so `tab` is fully in view, now and again once the layout has placed it (a new tab widens the row
        only later)."""
        self._want = tab
        self._ensure()
        QTimer.singleShot(0, self._ensure)

    def _ensure(self):
        t = self._want
        try:
            if t is not None and t.parent() is not None:
                self.area.ensureWidgetVisible(t, 24, 0)
        except RuntimeError:                      # (its tab was closed and deleted)
            self._want = None

    def eventFilter(self, obj, e):
        if e.type() == QEvent.Wheel:              # either wheel direction scrolls the tabs sideways
            d = e.angleDelta()
            self.scroll_by(-(d.y() or d.x()) // 2)
            return True
        return super().eventFilter(obj, e)


class DocTab(QFrame):
    """One open slide in the tab strip above the viewer: as wide as its name needs, between MIN_W and MAX_W (a
    longer name is shortened in the middle)."""
    clicked = Signal()
    closed = Signal()
    MIN_W, MAX_W = 110, 340
    WIDTH = MIN_W
    PAD = 50                        # close button and margins
    TOP = 6                         # the gray shape starts this far below the strip's top

    def __init__(self, name):
        super().__init__()
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip(name)
        self.setFixedSize(self.WIDTH, HEADER_H)
        self.setAttribute(Qt.WA_Hover, True)
        self.active = self.hovered = False
        self.divider = True
        h = QHBoxLayout(self)
        h.setContentsMargins(14, 0, 6, 0)
        h.setSpacing(8)
        self.name = name
        self.text = label(name, "docTabText")
        h.addWidget(self.text, 1)
        self.close_btn = QToolButton()
        self.close_btn.setObjectName("tabClose")
        self.close_btn.setToolTip("Close slide")
        self.close_btn.setIconSize(QSize(14, 14))
        self.close_btn.clicked.connect(self.closed)
        h.addWidget(self.close_btn)
        self.set_active(False)

    def _refresh(self):
        show_close = self.active or self.hovered
        self.close_btn.setIcon(icons.icon("close", 14, theme.TEXT_DIM, theme.TEXT) if show_close else QIcon())
        self.close_btn.setEnabled(show_close)
        fm = self.text.fontMetrics()
        w = max(self.MIN_W, min(self.MAX_W, fm.horizontalAdvance(self.name) + self.PAD + 4))
        if w != self.width():
            self.setFixedWidth(w)
        self.text.setText(fm.elidedText(self.name, Qt.ElideMiddle, w - self.PAD))
        self.update()

    def set_active(self, active):
        self.active = active
        self.setObjectName("docTab" if active else "docTabInactive")
        self.text.setObjectName("docTabText" if active else "docTabTextDim")
        for w in (self, self.text):
            w.style().unpolish(w)
            w.style().polish(w)
        self._refresh()

    def enterEvent(self, e):
        self.hovered = True
        self._refresh()
        super().enterEvent(e)

    def leaveEvent(self, e):
        self.hovered = False
        self._refresh()
        super().leaveEvent(e)

    def paintEvent(self, e):
        super().paintEvent(e)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        if self.active or self.hovered:   # a lighter gray, rounded on top and running into the strip's bottom edge
            r = QRectF(0, self.TOP, self.width(), self.height() - self.TOP + 6)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(theme.DOC_TAB if self.active else theme.DOC_TAB_HOVER))
            p.setClipRect(QRectF(0, 0, self.width(), self.height()))
            p.drawRoundedRect(r, 6, 6)
        if self.divider and not self.active and not self.hovered:   # a clear line between tabs (none beside a shaded one)
            p.setPen(QPen(QColor(theme.GRID), 1))
            p.drawLine(QPointF(self.width() - 0.5, 12), QPointF(self.width() - 0.5, self.height() - 10))

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.clicked.emit()
        elif e.button() == Qt.MiddleButton:
            self.closed.emit()
