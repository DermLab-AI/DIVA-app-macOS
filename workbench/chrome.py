"""DIVA's window chrome: every dialog drawn like the floating panels (Display histograms, the toolbars).

`PanelDialog` is the base: a frameless window with the toolbars' fill and hairline edge, rounded corners, a
soft shadow, and a header with grip dots, the title in small capitals and a close button. It moves by its
header; a resizable one has a grip in its bottom-right corner. Subclasses lay out `self.body`.

`ask`, `get_text`, `get_item` and `pick_color` replace Qt's stock question, text, list and color prompts
with the same look. Files are still chosen in the system's own file dialog (its places, recent folders and
search are worth more than matching looks).
"""
from PySide6.QtCore import QPoint, QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (QComboBox, QDialog, QHBoxLayout, QLabel, QLineEdit, QPushButton, QSizeGrip,
                               QToolButton, QVBoxLayout, QWidget)

from . import icons, theme

RADIUS = 10
SHADOW = 14                      # px around the panel for its shadow
HEADER_H = 40


class _Grip(QSizeGrip):
    """The resize grip: two short diagonal strokes, like the viewer's overview and label grips."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setFixedSize(16, 16)
        self.setCursor(Qt.SizeFDiagCursor)

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(QColor(theme.TEXT_DIM), 1.3, Qt.SolidLine, Qt.RoundCap))
        w, h = self.width(), self.height()
        for d in (5, 10):
            p.drawLine(QPointF(w - 3, h - 3 - d), QPointF(w - 3 - d, h - 3))
        p.end()


class PanelDialog(QDialog):
    """A dialog drawn like DIVA's floating panels. Lay out `self.body`; the header shows windowTitle()."""

    def __init__(self, parent=None, resizable=False):
        super().__init__(parent)
        self.setWindowFlags(Qt.Dialog | Qt.FramelessWindowHint)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setObjectName("dialog")
        self._drag = None
        outer = QVBoxLayout(self)
        outer.setContentsMargins(SHADOW, SHADOW, SHADOW, SHADOW)
        outer.setSpacing(0)
        head = self.header = QWidget()
        head.setFixedHeight(HEADER_H)
        hl = QHBoxLayout(head)
        hl.setContentsMargins(30, 0, 8, 0)
        hl.setSpacing(4)
        self.title_label = QLabel("")
        self.title_label.setObjectName("sectionTitle")
        self.title_label.setAttribute(Qt.WA_TransparentForMouseEvents)     # the header moves the window
        hl.addWidget(self.title_label, 1)
        self.close_button = QToolButton()
        self.close_button.setObjectName("iconButton")
        self.close_button.setIcon(icons.icon("close", 16, theme.TEXT_DIM, theme.TEXT, hover_color=theme.TEXT))
        self.close_button.setIconSize(QSize(16, 16))
        self.close_button.setToolTip("Close")
        self.close_button.setCursor(Qt.PointingHandCursor)
        self.close_button.setFocusPolicy(Qt.NoFocus)
        self.close_button.clicked.connect(self.reject)
        hl.addWidget(self.close_button)
        outer.addWidget(head)
        self.body = QWidget()
        outer.addWidget(self.body, 1)
        self.grip = None
        if resizable:
            self.grip = _Grip(self)
        self.windowTitleChanged.connect(self._title)

    def _title(self, text):
        self.title_label.setText(text.upper())
        self.title_label.setToolTip(text if len(text) > 48 else "")

    # look
    def panel_rect(self):
        return QRectF(self.rect()).adjusted(SHADOW + 0.5, SHADOW + 0.5, -SHADOW - 0.5, -SHADOW - 0.5)

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = self.panel_rect()
        p.setPen(Qt.NoPen)
        for i in range(SHADOW, 0, -2):                  # soft shadow: rings fading outwards
            p.setBrush(QColor(0, 0, 0, int(36 * (1 - i / SHADOW) ** 2) + 2))
            p.drawRoundedRect(r.adjusted(-i, -i + 3, i, i + 3), RADIUS + i, RADIUS + i)
        p.setPen(QPen(QColor(theme.HUD_LINE), 1))
        p.setBrush(QColor(theme.HUD_BG))
        p.drawRoundedRect(r, RADIUS, RADIUS)
        p.setPen(Qt.NoPen)                               # grip dots: 2 x 3, where it moves from
        p.setBrush(QColor(theme.TEXT_FAINT))
        cy = SHADOW + HEADER_H / 2
        for dx in (0, 4):
            for dy in (-4, 0, 4):
                p.drawEllipse(QPointF(SHADOW + 15 + dx, cy + dy), 1.1, 1.1)
        p.end()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self.grip is not None:
            self.grip.move(self.width() - SHADOW - self.grip.width() - 3, self.height() - SHADOW - self.grip.height() - 3)
            self.grip.raise_()

    # moving by the header
    def _in_header(self, pos):
        r = self.panel_rect()
        return r.left() <= pos.x() <= r.right() and r.top() <= pos.y() <= r.top() + HEADER_H

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton and self._in_header(e.position()):
            self._drag = e.globalPosition().toPoint() - self.frameGeometry().topLeft()
            self.setCursor(Qt.ClosedHandCursor)
            e.accept()
            return
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if self._drag is not None:
            self.move(e.globalPosition().toPoint() - self._drag)
            e.accept()
            return
        self.setCursor(Qt.OpenHandCursor if self._in_header(e.position()) else Qt.ArrowCursor)
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        if self._drag is not None:
            self._drag = None
            self.setCursor(Qt.OpenHandCursor)
            e.accept()
            return
        super().mouseReleaseEvent(e)

    def showEvent(self, e):
        super().showEvent(e)
        self.setMouseTracking(True)
        par = self.parentWidget()
        if par is not None and not getattr(self, "_placed", False):    # over the middle of its window, once
            self._placed = True
            win = par.window()
            c = win.frameGeometry().center()
            self.move(c.x() - self.width() // 2, c.y() - self.height() // 2)


def _buttons(dlg, ok_text, cancel_text="Cancel"):
    """Cancel, then the main button (primary, the default for Enter), on the right."""
    row = QHBoxLayout()
    row.setSpacing(8)
    row.addStretch(1)
    cancel = QPushButton(cancel_text)
    cancel.clicked.connect(dlg.reject)
    ok = QPushButton(ok_text)
    ok.setObjectName("primary")
    ok.setDefault(True)
    ok.clicked.connect(dlg.accept)
    if cancel_text:
        row.addWidget(cancel)
    row.addWidget(ok)
    for b in (cancel, ok):
        b.setMinimumWidth(88)
    return row, ok, cancel


class MessageDialog(PanelDialog):
    """A question or notice: the text, then Cancel and the main button."""

    def __init__(self, parent, title, text, ok_text="OK", cancel_text="Cancel"):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.message_text = text                 # (the session log records it)
        v = QVBoxLayout(self.body)
        v.setContentsMargins(20, 2, 18, 16)
        v.setSpacing(16)
        msg = QLabel(text)
        msg.setWordWrap(True)
        msg.setObjectName("body")
        msg.setTextInteractionFlags(Qt.TextSelectableByMouse)
        msg.setMinimumWidth(320)
        msg.setMaximumWidth(460)
        v.addWidget(msg)
        row, self.ok, self.cancel = _buttons(self, ok_text, cancel_text)
        v.addLayout(row)


def ask(parent, title, text, ok_text="OK", cancel_text="Cancel"):
    """A question with two answers: True for `ok_text`."""
    return MessageDialog(parent, title, text, ok_text, cancel_text).exec() == QDialog.Accepted


class _InputDialog(PanelDialog):
    def __init__(self, parent, title, label, field, ok_text="OK"):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.message_text = label
        v = QVBoxLayout(self.body)
        v.setContentsMargins(20, 2, 18, 16)
        v.setSpacing(10)
        lb = QLabel(label)
        lb.setWordWrap(True)
        lb.setObjectName("dim")
        lb.setMaximumWidth(420)
        v.addWidget(lb)
        field.setMinimumWidth(340)
        v.addWidget(field)
        v.addSpacing(6)
        row, self.ok, self.cancel = _buttons(self, ok_text)
        v.addLayout(row)
        self.field = field
        field.setFocus()


def get_text(parent, title, label, text=""):
    """(text, ok), like QInputDialog.getText."""
    f = QLineEdit(text)
    f.selectAll()
    d = _InputDialog(parent, title, label, f)
    ok = d.exec() == QDialog.Accepted
    return f.text(), ok


def get_item(parent, title, label, items, current=0, editable=False):
    """(item, ok), like QInputDialog.getItem: a dropdown of `items`, typed into when `editable`."""
    f = QComboBox()
    f.addItems([str(i) for i in items])
    f.setEditable(editable)
    if items:
        f.setCurrentIndex(min(max(current, 0), len(items) - 1))
    d = _InputDialog(parent, title, label, f)
    ok = d.exec() == QDialog.Accepted
    return f.currentText(), ok


def pick_color(parent, current, title="Color"):
    """A color (QColor; invalid when canceled): Qt's color picker inside a DIVA panel."""
    from PySide6.QtWidgets import QColorDialog
    d = PanelDialog(parent)
    d.setWindowTitle(title)
    v = QVBoxLayout(d.body)
    v.setContentsMargins(14, 0, 14, 14)
    v.setSpacing(10)
    cd = QColorDialog(QColor(current))
    cd.setOptions(QColorDialog.DontUseNativeDialog | QColorDialog.NoButtons)
    cd.setWindowFlags(Qt.Widget)
    cd.setObjectName("embeddedPicker")                # an id beats the theme's QDialog background
    cd.setStyleSheet("QDialog#embeddedPicker { background: transparent; }")
    v.addWidget(cd)
    row, _ok, _cancel = _buttons(d, "OK")
    v.addLayout(row)
    if d.exec() != QDialog.Accepted:
        return QColor()
    return cd.currentColor()
