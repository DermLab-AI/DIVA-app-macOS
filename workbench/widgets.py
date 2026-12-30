"""Small widgets and helpers shared by the side panels and dialogs: labels, key / value lists, buttons,
sections and pages, slider and list rows, the sparkline and training curve, menus, color swatches."""

import math

from PySide6.QtCore import QEvent, QItemSelectionModel, QObject, QPointF, QRectF, QSize, QTimer, Qt, Signal
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (QAbstractScrollArea, QAbstractSlider, QAbstractSpinBox, QApplication, QButtonGroup,
                               QComboBox, QFrame, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QMenu, QPushButton,
                               QScrollArea, QScrollBar, QSizePolicy, QSlider, QToolButton, QTreeWidget, QVBoxLayout,
                               QWidget)

from . import chrome, icons, theme


KEY_COL = 92   # width of the label column in every key/value list, so they align


# ================================================================ primitives
def label(text, obj=None, wrap=False):
    lb = QLabel(text)
    if obj:
        lb.setObjectName(obj)
    lb.setWordWrap(wrap)
    return lb


class OneLine(QLabel):
    """A status line that never takes more than one line: too long for the panel, it ends in "…" and its tooltip
    has the whole text (and `tip`, the details). text() gives the whole text."""

    def __init__(self, obj=None):
        super().__init__()
        if obj:
            self.setObjectName(obj)
        self.setWordWrap(False)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)     # never widens the panel
        self._full, self._tip = "", ""

    def setText(self, text, tip=""):
        self._full, self._tip = str(text or ""), str(tip or "")
        self._fit()

    def text(self):
        return self._full

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._fit()

    def _fit(self):
        shown = self.fontMetrics().elidedText(self._full, Qt.ElideRight, max(10, self.width()))
        QLabel.setText(self, shown)
        tip = self._full if shown != self._full else ""
        self.setToolTip("\n".join(x for x in (tip, self._tip) if x))


class WheelGuard(QObject):
    """The mouse wheel never changes a dropdown, number box or slider that sits in a scrolling panel: it scrolls
    the panel instead (scrolling down a tab passed over Resolution and changed it). Installed on the application.
    Clicking, dragging and typing work as before."""

    _busy = False

    def eventFilter(self, obj, ev):
        # (a scrollbar is a slider too: it must keep its wheel, or the wheel passed to it comes straight back here,
        # over and over, until Python's stack runs out)
        if (ev.type() == QEvent.Wheel and not self._busy and isinstance(obj, (QComboBox, QAbstractSpinBox,
                                                                              QAbstractSlider))
                and not isinstance(obj, QScrollBar)):
            area = obj.parent()
            while area is not None and not isinstance(area, QAbstractScrollArea):
                area = None if area.isWindow() else area.parent()     # (a popup's own slider keeps its wheel)
            if area is not None:
                self._busy = True
                try:
                    QApplication.sendEvent(area.verticalScrollBar(), ev)
                finally:
                    self._busy = False
                return True
        return False


def divider():
    d = QFrame()
    d.setObjectName("divider")
    return d


def plain_icon(pm):
    """An icon that keeps its colors in a selected row (Qt tints them otherwise: a blue class turned green)."""
    ic = QIcon(pm)
    ic.addPixmap(pm, QIcon.Selected)
    return ic


def dot_icon(color, size=10):
    pm = QPixmap(size * 2, size * 2)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(color))
    p.drawEllipse(QRectF(3, 3, size * 2 - 6, size * 2 - 6))
    p.end()
    pm.setDevicePixelRatio(2)
    return plain_icon(pm)


def dot(color, size=8):
    lb = QLabel()
    lb.setPixmap(dot_icon(color, size).pixmap(QSize(size, size)))
    lb.setFixedSize(size + 4, size + 4)
    lb.setAlignment(Qt.AlignCenter)
    return lb


def placeholder(text, height=96):
    frame = QFrame()
    frame.setObjectName("placeholder")
    frame.setMinimumHeight(height)
    lay = QVBoxLayout(frame)
    lb = label(text, "placeholderText", wrap=True)
    lb.setAlignment(Qt.AlignCenter)
    lay.addWidget(lb)
    return frame


def kv(rows):
    """Aligned key / value list."""
    g = QGridLayout()
    g.setContentsMargins(0, 0, 0, 0)
    g.setHorizontalSpacing(12)
    g.setVerticalSpacing(7)
    g.setColumnMinimumWidth(0, KEY_COL)
    g.setColumnStretch(1, 1)
    values = {}
    for i, (k, v) in enumerate(rows):
        g.addWidget(label(k, "kvKey"), i, 0, Qt.AlignTop)
        val = label(v, "kvValue", wrap=True)
        g.addWidget(val, i, 1)
        values[k] = val
    return g, values


def button(text, primary=False, icon=None, obj=None):
    b = QPushButton(text)
    if primary:
        b.setObjectName("primary")
    elif obj:
        b.setObjectName(obj)
    if icon:
        col = theme.ACCENT_TEXT if primary else theme.TEXT_DIM
        b.setIcon(icons.icon(icon, 16, col, theme.TEXT if not primary else col))
        b.setIconSize(QSize(16, 16))
    return b


def row(*widgets, stretch_last=False, spacing=8):
    h = QHBoxLayout()
    h.setContentsMargins(0, 0, 0, 0)
    h.setSpacing(spacing)
    for w in widgets:
        if w is None:
            h.addStretch()
        elif isinstance(w, QWidget):
            h.addWidget(w, 1 if stretch_last and w is widgets[-1] else 0)
        else:
            h.addLayout(w)
    return h


def form_row(name, widget):
    h = QHBoxLayout()
    h.setContentsMargins(0, 0, 0, 0)
    h.setSpacing(12)
    k = label(name, "kvKey")
    k.setFixedWidth(KEY_COL)
    h.addWidget(k)
    if isinstance(widget, QWidget):
        h.addWidget(widget, 1)
    else:                                 # a layout (e.g. a slider and its value): no parentless widget to wrap it
        h.addLayout(widget, 1)
    return h


class Section(QWidget):
    """A titled block in a panel. Sections are separated by hairlines, not boxes."""

    def __init__(self, title, trailing=None):
        super().__init__()
        self.title_text = title             # (the session log says where a click was)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 14, 14, 16)
        outer.setSpacing(12)
        head = QHBoxLayout()
        head.setSpacing(8)
        head.addWidget(label(title.upper(), "sectionTitle"))
        head.addStretch()
        if trailing is not None:
            head.addWidget(trailing)
        outer.addLayout(head)
        self.body = QVBoxLayout()
        self.body.setContentsMargins(0, 0, 0, 0)
        self.body.setSpacing(10)
        outer.addLayout(self.body)

    def add(self, item):
        if isinstance(item, QWidget):
            self.body.addWidget(item)
        else:
            self.body.addLayout(item)
        return item


class _FoldHead(QPushButton):
    """A folding section's title row; while it is shut, `summary` says at the right what is in it."""
    summary = ""

    def paintEvent(self, e):
        super().paintEvent(e)
        if not self.summary:
            return
        p = QPainter(self)
        f = theme.font(12)
        f.setLetterSpacing(QFont.PercentageSpacing, 100)      # (not the title's wide letters)
        p.setFont(f)
        p.setPen(QColor(theme.TEXT_DIM))
        left = self.fontMetrics().horizontalAdvance(self.text()) + 48
        r = self.rect().adjusted(left, 0, -10, 0)
        p.drawText(r, Qt.AlignRight | Qt.AlignVCenter, p.fontMetrics().elidedText(self.summary, Qt.ElideRight, r.width()))


class FoldSection(QWidget):
    """A Section that folds: a click on its title row opens or shuts it. Sections sharing a `group` (a list) are an
    accordion: opening one shuts the others. `trailing`: a widget at the title's right, while it is open."""
    opened = Signal(object)

    def __init__(self, title, group=None, trailing=None):
        super().__init__()
        self.title_text = title
        outer = QVBoxLayout(self)
        outer.setContentsMargins(6, 6, 6, 6)        # (the title row reaches 8 px past the text: its hover fill)
        outer.setSpacing(4)
        self.head = _FoldHead(title.upper())
        self.head.setFocusPolicy(Qt.StrongFocus)
        self.head.setObjectName("foldHead")
        self.head.setCursor(Qt.PointingHandCursor)
        self.head.setIconSize(QSize(14, 14))
        self.head.clicked.connect(lambda: self.set_open(not self.is_open()))
        self.trailing, self._summary = trailing, ""
        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(4)
        top.addWidget(self.head, 1)
        if trailing is not None:
            top.addWidget(trailing)
        outer.addLayout(top)
        self.inner = QWidget()
        self.body = QVBoxLayout(self.inner)
        self.body.setContentsMargins(8, 6, 8, 10)
        self.body.setSpacing(10)
        outer.addWidget(self.inner)
        self.group = group
        if group is not None:
            group.append(self)
        self.set_open(False)

    def add(self, item):
        if isinstance(item, QWidget):
            self.body.addWidget(item)
        else:
            self.body.addLayout(item)
        return item

    def is_open(self):
        return not self.inner.isHidden()

    def set_summary(self, text):
        self._summary = text
        self.head.summary = "" if self.is_open() else text
        self.head.update()

    def set_open(self, on):
        self.inner.setVisible(bool(on))
        if self.trailing is not None:
            self.trailing.setVisible(bool(on))
        self.set_summary(self._summary)
        self.head.setIcon(icons.icon("chevron-down" if on else "chevron-right", 14, theme.TEXT_DIM, theme.TEXT))
        if on:
            for other in self.group or ():
                if other is not self and other.is_open():
                    other.set_open(False)
            self.opened.emit(self)


class Page(QScrollArea):
    """Scrolling column of sections for one right-panel tab."""

    def __init__(self):
        super().__init__()
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setFrameShape(QFrame.NoFrame)
        inner = QWidget()
        self.col = QVBoxLayout(inner)
        self.col.setContentsMargins(0, 0, 0, 12)
        self.col.setSpacing(0)
        self.setWidget(inner)
        inner.installEventFilter(self)
        self._count = 0

    # A page can't scroll sideways, so whatever is wider than it would be cut off without a sign. Instead the
    # page asks for its contents' width, and the panel (and the splitter) never gets narrower than that.
    def minimumSizeHint(self):
        base = super().minimumSizeHint()
        need = self.widget().minimumSizeHint().width() + self.width() - self.viewport().width()
        return QSize(max(base.width(), need), base.height())

    def eventFilter(self, obj, event):
        if obj is self.widget() and event.type() == QEvent.LayoutRequest:
            self._fit_dividers()
            self.updateGeometry()
        return super().eventFilter(obj, event)

    def _fit_dividers(self):
        """One line between two shown sections: those around a hidden section would stack into a thick one."""
        seen, line = False, None
        lines, shown = [], set()
        for w in (self.col.itemAt(i).widget() for i in range(self.col.count())):
            if w is None:
                continue
            if w.objectName() == "divider":
                lines.append(w)
                line = line or w
            elif not w.isHidden():
                if seen and line is not None:
                    shown.add(line)
                seen, line = True, None
        for w in lines:
            if w.isHidden() == (w in shown):
                w.setVisible(w in shown)

    def add(self, section):
        if self._count:
            self.col.addWidget(divider())
        self.col.addWidget(section)
        self._count += 1
        return section

    def finish(self):
        self.col.addStretch()


class SliderRow(QWidget):
    valueChanged = Signal(float)

    def __init__(self, name, lo, hi, value, step=1.0, suffix="", decimals=0, zero=None):
        super().__init__()
        self.step, self.suffix, self.decimals = step, suffix, decimals
        self.zero = zero                    # what 0 is called ("Off"), or None
        g = QGridLayout(self)
        g.setContentsMargins(0, 0, 0, 0)
        g.setVerticalSpacing(4)
        g.addWidget(label(name, "kvKey"), 0, 0)
        self.val = label("", "kvValue")
        self.val.setAlignment(Qt.AlignRight)
        g.addWidget(self.val, 0, 1)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(int(round(lo / step)), int(round(hi / step)))
        self.slider.setValue(int(round(value / step)))
        self.slider.valueChanged.connect(self._changed)
        g.addWidget(self.slider, 1, 0, 1, 2)
        self._changed(self.slider.value())

    def _changed(self, v):
        x = v * self.step
        self.val.setText(self.zero if self.zero and not v else f"{x:.{self.decimals}f}{self.suffix}")
        self.valueChanged.emit(x)


# ================================================================ charts
class TrainingCurve(QWidget):
    """The training chart: training loss and validation loss (on the areas kept back to check it, never trained on),
    as plain lines over the training time: a point every few seconds while it trains, and when changed labels join.
    A circle marks the saved model, and a line below says when that was and its loss. When validation loss turns up while training loss keeps falling, the model is
    overfitting; once both level off, more training won't help much (Stop). Curves saved before 2026-11-23 had
    a point per step of the fit and are drawn along those steps. Shown from the start, empty until it trains."""
    TRAIN_COLOR = "#6f7480"

    def __init__(self):
        super().__init__()
        self.setFixedHeight(166)
        self.train, self.val, self.tx, self.acc = [], [], [], []
        self.score, self.plain = [], None      # nucleus detector: cells found per epoch, and InstanSeg's own
        self.stop = None                # why training stopped, or None while it trains
        self.checkpoint = None         # the saved model: {"time", "loss"} ("of": "train" without validation; "epoch")

    def set_data(self, train, val, t=None):
        self.train = [None if v is None else float(v) for v in (train or [])]
        self.val = [None if v is None else float(v) for v in (val or [])]
        self.tx = [float(v) for v in (t or [])]
        self.update()

    def set_curve(self, cv):
        """A saved or live curve: {"train", "val"} losses, with "t" (seconds) when recorded over time."""
        cv = cv or {}
        self.acc = [float(v) for v in cv.get("acc") or [] if v is not None]
        self.stop = (cv.get("stop") or [None])[0]
        self.checkpoint = cv.get("checkpoint")
        self.score, self.plain = [float(v) for v in cv.get("score") or []], cv.get("plain")
        self.set_data(cv.get("train"), cv.get("val"), cv.get("t"))
        tip = "Training / validation loss"
        if self.score:
            tip = "Cell score on dots not learned from"
            tip += (f"\nSaved epoch {self.checkpoint['epoch']:,}, {self.checkpoint['score'] * 100:.0f}%"
                    if self.checkpoint else "\nNo epoch beats InstanSeg yet")
        elif self.checkpoint:
            ep, loss = self.checkpoint.get("epoch"), self.checkpoint["loss"]
            what = "training" if self.checkpoint.get("of") == "train" else "validation"
            tip += "\n" + (f"Saved epoch {ep:,}" if ep else "Saved model") + f", {what} loss {loss:.4g}"
        else:
            tip += "\nBoth flat for a while: Stop"
        self.setToolTip(tip)

    def has_data(self):
        return bool(self.train or self.val or self.acc)

    def saved_text(self):
        """The line under the chart: when the saved model was reached and its loss (or cell score)."""
        ck = self.checkpoint
        if not ck or not self.tx:
            return ""
        what = (f"{ck['score'] * 100:.0f}%" if self.score else
                f"{'train' if ck.get('of') == 'train' else 'val'} loss {ck['loss']:.2g}")
        t = ck["time"] - self.tx[0]
        return f"Saved at {_time_text(t) if t >= 0.5 else '0 s'}, {what}"

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setFont(theme.font(10))
        cells = bool(self.score)                  # a detector shows the cell score; the others their losses
        if cells:
            n, allv = len(self.score), self.score + [self.plain]
            lo = max(0.0, math.floor((min(allv) - 0.02) * 10) / 10)
            top = min(1.0, math.ceil((max(allv) + 0.02) * 10) / 10)
            label = lambda v: f"{v * 100:.0f}%"
            series_list = (([self.plain] * n, self.TRAIN_COLOR), (self.score, theme.ACCENT_BRIGHT))
        else:
            n = max(len(self.train), len(self.val))
            allv = [v for v in self.train + self.val if v is not None]
            lo, top = 0.0, max(allv) if allv else 1.0
            top = top if top > 0 else 1.0
            label = lambda v: f"{v:.2g}"
            series_list = ((self.train, self.TRAIN_COLOR), (self.val, theme.ACCENT_BRIGHT))
        left = max(p.fontMetrics().horizontalAdvance(label(lo + (top - lo) * i / 3)) for i in range(4)) + 10
        r = QRectF(self.rect()).adjusted(left, 8, -8, -56)      # (below: the time axis, the key, the saved point)
        for i in range(4):
            v = lo + (top - lo) * i / 3
            y = r.bottom() - i / 3 * r.height()
            p.setPen(QPen(QColor(theme.BORDER_STRONG if i == 0 else theme.BORDER), 1))
            p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
            p.setPen(QColor(theme.TEXT_FAINT))
            p.drawText(QRectF(0, y - 7, r.left() - 6, 14), Qt.AlignRight | Qt.AlignVCenter, label(v))
        if not allv:
            p.setPen(QColor(theme.TEXT_FAINT))
            p.setFont(theme.font(11))
            p.drawText(r, Qt.AlignCenter, "Train again to see its loss curve" if self.acc else "Shows here as it trains")
            return
        span = None
        if len(self.tx) == n and n and self.tx[-1] > 0:              # along the training time, from the first point
            t0 = self.tx[0]                                           # (so the line starts at the left edge)
            span = _nice_span(max(self.tx[-1] - t0, 1e-9))
            xs = [(v - t0) / span for v in self.tx]
            p.setFont(theme.font(10))
            for tv in _time_ticks(span):                              # the time axis: true seconds / minutes
                x = r.left() + tv / span * r.width()
                p.setPen(QPen(QColor(theme.BORDER_STRONG), 1))
                p.drawLine(QPointF(x, r.bottom()), QPointF(x, r.bottom() + 3))
                p.setPen(QColor(theme.TEXT_FAINT))
                half = p.fontMetrics().horizontalAdvance(_time_text(tv)) / 2 + 1       # (the last one: not cut off)
                p.drawText(QRectF(min(x, self.width() - half) - 30, r.bottom() + 3, 60, 14), Qt.AlignCenter,
                           _time_text(tv))
        else:                                                         # (older curves: along the steps)
            xs = [i / max(n - 1, 1) for i in range(n)]
        pt = lambda x, v: QPointF(r.left() + x * r.width(),
                                  r.bottom() - min((v - lo) / (top - lo), 1.0) * r.height())
        for series, color in series_list:
            path, started = QPainterPath(), False
            for x, v in zip(xs, series):
                if v is None:
                    continue
                path.lineTo(pt(x, v)) if started else path.moveTo(pt(x, v))
                started = True
            p.setPen(QPen(QColor(color), 1.6))
            p.setBrush(Qt.NoBrush)
            p.drawPath(path)
        p.setFont(theme.font(10.5))
        y = r.bottom() + 22
        fm = p.fontMetrics()
        ck = self.checkpoint
        if ck and span:                                               # the saved model: a circle, and what it is
            def ring(point):
                p.setPen(QPen(QColor(self.TRAIN_COLOR if ck.get("of") == "train" else theme.ACCENT_BRIGHT), 1.5))
                p.setBrush(QColor(theme.BG))
                p.drawEllipse(point, 4.0, 4.0)
            ring(pt((ck["time"] - self.tx[0]) / span, ck["score" if cells else "loss"]))
            ring(QPointF(8.0, y + 23.5))
            p.setPen(QColor(theme.TEXT_DIM))
            p.drawText(QRectF(17, y + 16, self.width() - 17, 16), Qt.AlignLeft | Qt.AlignVCenter, self.saved_text())
        last = lambda s: next((v for v in reversed(s) if v is not None), None)
        # the newest losses while it trains; once it is done the saved model's (below) is the one that counts
        lt, lv = (None, None) if self.stop and ck else (last(self.train), last(self.val))
        x = 4.0                                        # (from the widget's left edge: room for both)
        keys = ((f"InstanSeg {self.plain * 100:.0f}%", self.TRAIN_COLOR),
                (f"Trained {self.score[-1] * 100:.0f}%", theme.ACCENT_BRIGHT)) if cells else (
            ("Train loss" + (f" {lt:.2g}" if lt is not None else ""), self.TRAIN_COLOR),
            ("Val loss" + (f" {lv:.2g}" if lv is not None else ""), theme.ACCENT_BRIGHT))
        for text, col in keys:
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(col))
            p.drawRoundedRect(QRectF(x, y + 5, 8, 3), 1.5, 1.5)
            p.setPen(QColor(theme.TEXT_DIM))
            w = fm.horizontalAdvance(text)
            p.drawText(QRectF(x + 13, y - 1, w + 2, 16), Qt.AlignLeft | Qt.AlignVCenter, text)
            x += 13 + w + 16


_TICK_S = (1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200)


def _tick_step(span):
    """Seconds between the time axis's labels: about 4 of them."""
    return next((t for t in _TICK_S if span / t <= 4), _TICK_S[-1])


def _nice_span(t):
    """The time axis's length: the training time rounded up to a whole step (so the last label sits at the end)."""
    st = _tick_step(t)
    return max(st, math.ceil(t / st) * st)


def _time_ticks(span):
    st = _tick_step(span)
    return [i * st for i in range(int(span // st) + 1)]


def _time_text(t):
    t = int(round(t))
    if t == 0:
        return "0"
    if t < 60:
        return f"{t} s"
    return f"{t // 60} min" if t % 60 == 0 else f"{t // 60}:{t % 60:02d}"


HEADER_H = 44   # shared by the database header, the slide tabs and the right-panel tabs


def _panel_header(title, count_label=None, button_icon=None, tip=""):
    bar = QFrame()
    bar.setObjectName("panelHeader")
    bar.setFixedHeight(HEADER_H)
    head = QHBoxLayout(bar)
    head.setContentsMargins(14, 0, 8, 0)
    head.setSpacing(8)
    head.addWidget(label(title, "panelTitle"))
    if count_label is not None:
        head.addWidget(count_label, 0, Qt.AlignVCenter)
    head.addStretch()
    bar.button = None
    if button_icon:
        b = QToolButton()
        b.setObjectName("iconButton")
        b.setIcon(icons.icon(button_icon, 16))
        b.setToolTip(tip)
        head.addWidget(b)
        bar.button = b
    return bar


class FolderTree(QTreeWidget):
    """Folder tree. Slides dragged from the slide
    list can be dropped on a folder (`on_slides_dropped(item, copy)` is called; Ctrl copies)."""
    on_slides_dropped = None
    slide_list = None

    def _ours(self, e):
        return self.slide_list is not None and e.source() is self.slide_list

    def dragEnterEvent(self, e):
        if self._ours(e):
            e.acceptProposedAction()
        else:
            e.ignore()

    def dragMoveEvent(self, e):
        it = self.itemAt(e.position().toPoint()) if self._ours(e) else None
        if it is None:
            e.ignore()
            return
        self.setCurrentItem(it, 0, QItemSelectionModel.NoUpdate)      # show where it will land
        e.setDropAction(Qt.CopyAction)        # never "move" to Qt: the list would remove the rows itself
        e.accept()

    def dropEvent(self, e):
        it = self.itemAt(e.position().toPoint()) if self._ours(e) else None
        if it is None or self.on_slides_dropped is None:
            e.ignore()
            return
        e.setDropAction(Qt.CopyAction)
        e.accept()
        copy = bool(e.modifiers() & Qt.ControlModifier)
        QTimer.singleShot(0, lambda: self.on_slides_dropped(it, copy))   # after the drag has finished

def _menu(parent, entries, notify):
    """Context menu from (text, slot) pairs; None is a separator, a slot of None is a placeholder,
    and a list of entries makes a submenu."""
    return fill_menu(QMenu(parent), entries, notify)


def fill_menu(m, entries, notify):
    """Add `entries` (as for _menu) to the menu `m`; returns it."""
    for e in entries:
        if e is None:
            m.addSeparator()
            continue
        text, slot = e[0], e[1]
        enabled = e[2] if len(e) > 2 else True
        if isinstance(slot, list):
            sub = m.addMenu(text)
            for se in slot:
                if se is None:
                    sub.addSeparator()
                    continue
                t, s = se[0], se[1]
                a = sub.addAction(t, s or (lambda *_, t=t: notify(f"{t}: not available yet")))
                a.setEnabled(se[2] if len(se) > 2 else True)
            sub.setEnabled(enabled)
            continue
        a = m.addAction(text, slot or (lambda *_, t=text: notify(f"{t.rstrip('…')}: not available yet")))
        a.setEnabled(enabled)
    return m


def swatch_icon(color, size=14):
    pm = QPixmap(size * 2, size * 2)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.scale(2, 2)
    p.setPen(QPen(QColor(theme.SHEEN), 1))
    p.setBrush(QColor(color))
    p.drawRoundedRect(QRectF(1.5, 1.5, size - 3, size - 3), 3.5, 3.5)
    p.end()
    pm.setDevicePixelRatio(2)
    return plain_icon(pm)


def _pick_colour(parent, current, title):
    c = chrome.pick_color(parent, current, title)
    return c.name() if c.isValid() else None


def _list_tree(columns=2):
    t = FolderTree()
    t.setObjectName("folders")
    t.setHeaderHidden(True)
    t.setColumnCount(columns)
    t.setIndentation(14)
    t.setIconSize(QSize(14, 14))
    t.setAllColumnsShowFocus(True)
    t.setMouseTracking(True)
    t.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    t.header().setStretchLastSection(False)
    t.header().setSectionResizeMode(0, QHeaderView.Stretch)
    if columns > 1:
        t.header().setSectionResizeMode(1, QHeaderView.ResizeToContents)
    t.setEditTriggers(QTreeWidget.EditKeyPressed)
    t.setContextMenuPolicy(Qt.CustomContextMenu)
    return t


def data_table(view):
    """Give a table of data (a QTreeWidget / QTreeView or QTableView) DIVA's one table look (theme: #dataTable):
    rows in two grays, hairlines between rows and columns, the header band. Returns the view."""
    view.setObjectName("dataTable")
    view.setAlternatingRowColors(True)
    if hasattr(view, "setShowGrid"):
        view.setShowGrid(False)                     # the lines are the cells' own (all views alike)
    if hasattr(view, "setUniformRowHeights"):
        view.setUniformRowHeights(True)
    view.style().unpolish(view)
    view.style().polish(view)
    return view


class DropdownDismiss(QObject):
    """A click outside an open dropdown only closes it. Qt would otherwise hand the same click to whatever is
    under it, which once opened Live Preview from a click meant to close a list. Install on the application."""

    def eventFilter(self, obj, ev):
        if (ev.type() == QEvent.MouseButtonPress and isinstance(obj, QWidget) and obj.isWindow()
                and obj.windowType() == Qt.Popup
                and (obj.inherits("QComboBoxPrivateContainer") or obj.objectName() == "modelPopup")
                and not obj.rect().contains(ev.position().toPoint())):
            obj.setAttribute(Qt.WA_NoMouseReplay)
        return False


class _ChoiceButton(QPushButton):
    """One choice: its whole name, cut with "…" when the panel is too narrow (the tooltip then has it)."""
    entered = Signal()

    def __init__(self, text, tip=""):
        super().__init__()
        self._full, self._tip = text, tip
        self.setObjectName("choice")
        self.setCheckable(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setAccessibleName(text)
        self._fit()

    def text(self):
        return self._full

    def sizeHint(self):
        return QSize(self.fontMetrics().horizontalAdvance(self._full) + 16, super().sizeHint().height())

    def minimumSizeHint(self):
        return QSize(28, super().minimumSizeHint().height())

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._fit()

    def _fit(self):
        shown = self.fontMetrics().elidedText(self._full, Qt.ElideRight, max(10, self.width() - 10))
        QPushButton.setText(self, shown)
        self.setToolTip("\n".join(x for x in (self._full if shown != self._full or self._tip else "", self._tip) if x))

    def enterEvent(self, e):
        super().enterEvent(e)
        if self.isEnabled():
            self.entered.emit()


class Choice(QFrame):
    """A few choices side by side, the chosen one filled: everything a dropdown would hide, one click each. It has a
    combo box's names (addItem, findData, currentData…). Signals: `activated` when someone picks one,
    `currentIndexChanged` however it changes, `highlighted` while the pointer is on one."""
    activated = Signal(int)
    currentIndexChanged = Signal(int)
    highlighted = Signal(int)

    def __init__(self, items=()):
        super().__init__()
        self.setObjectName("choiceBox")
        self._lay = QHBoxLayout(self)
        self._lay.setContentsMargins(2, 2, 2, 2)
        self._lay.setSpacing(2)
        self._group = QButtonGroup(self)
        self._data, self._index = [], -1
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        for it in items:
            self.addItem(*(it if isinstance(it, tuple) else (it,)))

    def buttons(self):
        return [self._lay.itemAt(i).widget() for i in range(self._lay.count())]

    def addItem(self, text, data=None, tip=""):
        b, i = _ChoiceButton(text, tip), len(self._data)
        self._data.append(data)
        self._group.addButton(b, i)
        self._lay.addWidget(b, 1)
        b.clicked.connect(lambda _c=False, i=i: self._picked(i))
        b.entered.connect(lambda i=i: self.highlighted.emit(i))
        if self._index < 0:
            self.setCurrentIndex(0)

    def addItems(self, texts):
        for t in texts:
            self.addItem(t)

    def clear(self):
        for b in self.buttons():
            self._group.removeButton(b)
            self._lay.removeWidget(b)
            b.hide()
            b.deleteLater()
        self._data, self._index = [], -1

    def _picked(self, i):
        if i == self._index:                 # (clicking the chosen one again changes nothing)
            return
        self.setCurrentIndex(i)
        self.activated.emit(i)

    def keyPressEvent(self, e):
        """Arrows, Home and End, as in a dropdown."""
        on = [i for i, b in enumerate(self.buttons()) if b.isEnabled()]
        at = on.index(self._index) if self._index in on else 0
        to = {Qt.Key_Left: at - 1, Qt.Key_Up: at - 1, Qt.Key_Right: at + 1, Qt.Key_Down: at + 1,
              Qt.Key_Home: 0, Qt.Key_End: len(on) - 1}.get(e.key())
        if to is None or not on:
            super().keyPressEvent(e)
            return
        i = on[max(0, min(len(on) - 1, to))]
        self.buttons()[i].setFocus()
        self._picked(i)

    def count(self):
        return len(self._data)

    def itemData(self, i):
        return self._data[i] if 0 <= i < len(self._data) else None

    def itemText(self, i):
        return self.buttons()[i].text() if 0 <= i < len(self._data) else ""

    def findData(self, data):
        return next((i for i, d in enumerate(self._data) if d == data), -1)

    def currentIndex(self):
        return self._index

    def currentData(self):
        return self.itemData(self._index)

    def currentText(self):
        return self.itemText(self._index)

    def setCurrentText(self, text):
        i = next((i for i, b in enumerate(self.buttons()) if b.text() == text), -1)
        if i >= 0:
            self.setCurrentIndex(i)

    def setCurrentIndex(self, i):
        if not 0 <= i < len(self._data):
            return
        self.buttons()[i].setChecked(True)
        if i != self._index:
            self._index = i
            self.currentIndexChanged.emit(i)


def _slim_combo(items):
    """Combo box that can shrink to the slim panel instead of growing to its longest item."""
    c = QComboBox()
    c.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
    c.setMinimumContentsLength(5)
    c.addItems(items)
    return c
