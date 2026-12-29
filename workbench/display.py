"""Display levels: black, gamma and white per RGB channel, for viewing only (like ZEISS ZEN's Display tab).

The slide's pixels are never changed: the GPU applies the levels as it draws (tile.frag), the CPU path
and the overview through a lookup table (`apply`). Analysis, training and exports read the original
pixels. Levels and the color profile (ICC) are exclusive: with ICC on, levels are paused.

The settings stay until reset (remembered between sessions) and can be saved to / loaded from a file.
"""
import json
import math
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPoint, QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import (QAbstractSpinBox, QDoubleSpinBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QPushButton,
                               QSizePolicy, QSpinBox, QToolButton, QVBoxLayout, QWidget)

from . import annotations as anno, dialogs, icons, slides as wsi, theme

CHANNELS = ("R", "G", "B")
CHANNEL_COLORS = ("#ff4d4d", "#4ddb6a", "#4d8bff")
GAMMA_MIN, GAMMA_MAX = 0.1, 5.0
BEST_FIT_CLIP = 0.001                   # fit(): this share of the darkest / brightest pixels goes to black / white
                                        # (not offered in the panel for now: mostly a fluorescence tool)


class Levels:
    """Black (0-255), white (0-255) and gamma per channel (R, G, B)."""

    def __init__(self, black=(0, 0, 0), gamma=(1.0, 1.0, 1.0), white=(255, 255, 255)):
        self.black, self.gamma, self.white = list(black), list(gamma), list(white)
        self._fix()

    def _fix(self):
        for c in range(3):
            b = int(round(min(max(self.black[c], 0), 254)))
            w = int(round(min(max(self.white[c], b + 1), 255)))
            self.black[c], self.white[c] = b, w
            self.gamma[c] = round(min(max(float(self.gamma[c]), GAMMA_MIN), GAMMA_MAX), 2)

    def copy(self):
        return Levels(self.black, self.gamma, self.white)

    def set(self, channels, black=None, gamma=None, white=None):
        """Set these values on the given channels (indices)."""
        for c in channels:
            if black is not None:
                self.black[c] = black
            if gamma is not None:
                self.gamma[c] = gamma
            if white is not None:
                self.white[c] = white
        self._fix()

    def is_identity(self):
        return self.black == [0, 0, 0] and self.white == [255, 255, 255] and self.gamma == [1.0, 1.0, 1.0]

    def key(self):
        return (tuple(self.black), tuple(self.gamma), tuple(self.white))

    def __eq__(self, other):
        return isinstance(other, Levels) and self.key() == other.key()

    def curve(self, c, x):
        """Output 0..1 of channel `c` for input values `x` (0..255, array)."""
        b, w = self.black[c], self.white[c]
        return np.clip((np.asarray(x, np.float64) - b) / (w - b), 0.0, 1.0) ** self.gamma[c]

    def lut(self):
        """(3, 256) uint8: R, G, B lookup tables."""
        x = np.arange(256)
        return np.stack([np.round(self.curve(c, x) * 255) for c in range(3)]).astype(np.uint8)

    def shader_numbers(self):
        """For tile.frag (0..1 scale): black, 1 / (white - black), gamma, each per channel."""
        lo = [b / 255 for b in self.black]
        scale = [255 / (w - b) for b, w in zip(self.black, self.white)]
        return lo, scale, list(self.gamma)

    def to_dict(self):
        return {"black": list(self.black), "gamma": list(self.gamma), "white": list(self.white)}

    @classmethod
    def from_dict(cls, d):
        def three(v):
            v = list(v) if isinstance(v, (list, tuple)) else [v] * 3
            if len(v) != 3:
                raise ValueError("expected 3 values per setting")
            return [float(x) for x in v]
        return cls(three(d.get("black", 0)), three(d.get("gamma", 1.0)), three(d.get("white", 255)))


# ---------------------------------------------------------------- applying (CPU)
def apply(img, lut):
    """`img` (QImage) through the lookup tables (3, 256): a new RGB32 QImage. The alpha is kept opaque."""
    if img is None or img.isNull():
        return img
    src = img if img.format() == QImage.Format_RGB32 else img.convertToFormat(QImage.Format_RGB32)
    a = wsi.qimage_array(src)
    h, w = a.shape[:2]
    out = np.empty((h, w, 4), np.uint8)
    out[..., 0] = lut[2][a[..., 0]]          # RGB32 in memory: B, G, R, x
    out[..., 1] = lut[1][a[..., 1]]
    out[..., 2] = lut[0][a[..., 2]]
    out[..., 3] = 255
    return QImage(out.data, w, h, w * 4, QImage.Format_RGB32).copy()


def histogram(img, tissue_only=True):
    """(3, 256) pixel counts of R, G, B in `img` (QImage), or None. With `tissue_only`, only the tissue:
    the darker side of an Otsu threshold on gray (the lighter side on a dark-background slide), so the
    glass doesn't swamp it; all pixels if that leaves under 1 %."""
    if img is None or img.isNull():
        return None
    src = img.convertToFormat(QImage.Format_RGB32)
    a = wsi.qimage_array(src)
    rgb = a[..., [2, 1, 0]].reshape(-1, 3)
    if tissue_only:
        grey = (rgb @ np.array([77, 150, 29], np.uint32) >> 8).astype(np.uint8)
        t = _otsu(grey)
        keep = (grey < t) & (grey >= 25) if np.median(grey) > 127 else grey > t
        if keep.sum() >= 0.01 * len(grey):
            rgb = rgb[keep]
    return np.stack([np.bincount(rgb[:, i], minlength=256)[:256] for i in range(3)]).astype(np.int64)


def _otsu(values):
    hist = np.bincount(values.ravel(), minlength=256).astype(np.float64)
    p = hist / max(1.0, hist.sum())
    omega, mu = np.cumsum(p), np.cumsum(p * np.arange(256))
    with np.errstate(divide="ignore", invalid="ignore"):
        sb = (mu[-1] * omega - mu) ** 2 / (omega * (1 - omega))
    return int(np.nanargmax(sb))


def fit(hist, clip):
    """(black, white) where `clip` of the pixels are darker / brighter (0: the darkest and brightest pixel)."""
    cum = np.cumsum(hist)
    n = cum[-1]
    if n <= 0:
        return 0, 255
    b = int(np.searchsorted(cum, n * clip, side="right")) if clip > 0 else int(np.argmax(hist > 0))
    w = int(np.searchsorted(cum, n * (1 - clip), side="left")) if clip > 0 else int(255 - np.argmax(hist[::-1] > 0))
    b, w = min(max(b, 0), 254), min(max(w, 0), 255)
    return (b, w) if w > b else (min(b, 254), min(b + 1, 255))


# ---------------------------------------------------------------- storage
def settings_folder(data_dir):
    return Path(data_dir) / "display"


def save_file(levels, path):
    Path(path).write_text(json.dumps({"diva": "display levels", **levels.to_dict()}, indent=2), encoding="utf-8")


def load_file(path):
    return Levels.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


# ---------------------------------------------------------------- the panel
DEFAULTS = {"black": 0, "gamma": 1.0, "white": 255}


def shift(start, chans, lead, kind, target):
    """Levels from `start` with the picked channels moved together: black / white by the same amount as
    the lead channel moves to `target`, gamma by the same factor (each channel keeps its own offset)."""
    lv = start.copy()
    for c in chans:
        if kind == "gamma":
            lv.gamma[c] = start.gamma[c] * target / start.gamma[lead]
        else:
            d = target - getattr(start, kind)[lead]
            getattr(lv, kind)[c] = getattr(start, kind)[c] + d
            if kind == "black":
                lv.black[c] = min(max(lv.black[c], 0), start.white[c] - 1)
            else:
                lv.white[c] = max(min(lv.white[c], 255), start.black[c] + 1)
    lv._fix()
    return lv


class CurveView(QWidget):
    """The histogram (R, G, B overlaid; tissue only) with the display curve over it, and under it a track
    with three handles: black (dark), gamma (gray), white (light), joined by the accent line like DIVA's
    sliders. Dragging a handle moves the picked channels together (each keeps its own offset); its value
    shows under it while held. A click on the track brings the nearest handle there; a double-click on a
    handle puts it back to its default."""
    changed = Signal()                  # the user moved a handle (levels already updated)

    PAD = 8                             # left / right: room for half a handle
    TRACK_GAP, TRACK_H, AXIS_H = 14, 3, 16
    R_HANDLE = 6

    def __init__(self, panel):
        super().__init__()
        self.win = panel
        self.hist = None                # (3, 256) or None
        self.log = True
        self.enabled_hist = True        # False while ICC is on: everything grayed
        self._drag = self._hover = None
        self._start = None              # levels when the drag began
        self.setMinimumSize(340, 172)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)   # a bigger panel: a bigger histogram
        self.setMouseTracking(True)

    # geometry
    def plot(self):
        return QRectF(self.PAD, 0.5, self.width() - 2 * self.PAD,
                      self.height() - self.TRACK_GAP - self.AXIS_H - 6)

    def track_y(self):
        return self.plot().bottom() + self.TRACK_GAP

    def x_of(self, v):
        p = self.plot()
        return p.left() + v / 255 * p.width()

    def v_of(self, x):
        p = self.plot()
        return (x - p.left()) / p.width() * 255

    def handles(self, lv=None):
        """{'black'|'gamma'|'white': x} for the first picked channel."""
        lv, c = lv or self.win.levels, self.win.lead()
        b, w = lv.black[c], lv.white[c]
        return {"black": self.x_of(b), "gamma": self.x_of(b + (w - b) * 0.5 ** lv.gamma[c]), "white": self.x_of(w)}

    # drawing
    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = self.plot()
        on = self.enabled_hist
        frame = QPainterPath()
        frame.addRoundedRect(r, 6, 6)
        p.fillPath(frame, QColor(theme.BG_DEEP))
        p.save()
        p.setClipPath(frame)
        p.setPen(QPen(QColor(theme.BORDER), 1))
        for k in (1, 2, 3):
            x = round(self.x_of(64 * k)) + 0.5
            p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
        y = round(r.center().y()) + 0.5
        p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
        sel = set(self.win.selected())
        if self.hist is not None:
            h = self.hist.astype(np.float64)
            h = np.log1p(h) if self.log else h
            top = max(h.max(), 1e-9)
            for c in sorted(range(3), key=lambda c: c in sel):      # picked channels drawn last, on top
                path = QPainterPath(QPointF(r.left(), r.bottom()))
                for v in range(256):
                    path.lineTo(self.x_of(v), r.bottom() - h[c, v] / top * (r.height() - 10))
                path.lineTo(r.right(), r.bottom())
                col = QColor(CHANNEL_COLORS[c] if on else theme.TEXT_FAINT)
                fill = QColor(col)
                fill.setAlpha((34 if c in sel else 10) if on else 12)
                col.setAlpha((210 if c in sel else 60) if on else 70)
                p.setPen(QPen(col, 1))
                p.setBrush(fill)
                p.drawPath(path)
        lv = self.win.levels
        xs = np.linspace(0, 255, 200)
        same = len({(lv.black[c], lv.gamma[c], lv.white[c]) for c in range(3)}) == 1
        for c in ([0] if same else sorted(range(3), key=lambda c: c in sel)):
            ys = lv.curve(c, xs)
            poly = QPolygonF([QPointF(self.x_of(x), r.bottom() - y * (r.height() - 1)) for x, y in zip(xs, ys)])
            if not on:                                           # paused: everything grayed
                col = QColor(theme.TEXT_FAINT)
            elif same:
                col = QColor(theme.TEXT)
            else:                                                # picked channels in color, others gray
                col = QColor(CHANNEL_COLORS[c] if c in sel else theme.TEXT_FAINT)
            p.setPen(QPen(col, 1.6, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            p.setBrush(Qt.NoBrush)
            p.drawPolyline(poly)
        p.restore()
        p.setPen(QPen(QColor(theme.BORDER_STRONG), 1))
        p.setBrush(Qt.NoBrush)
        p.drawPath(frame)

        # track: groove, the accent line from black to white, handles
        hx = self.handles()
        ty = self.track_y()
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(theme.BORDER_STRONG))
        p.drawRoundedRect(QRectF(r.left(), ty - 1.5, r.width(), self.TRACK_H), 1.5, 1.5)
        p.setBrush(QColor(theme.ACCENT_BRIGHT if on else theme.TEXT_FAINT))
        p.drawRoundedRect(QRectF(hx["black"], ty - 1.5, hx["white"] - hx["black"], self.TRACK_H), 1.5, 1.5)
        styles = {"black": (theme.BG_DEEP, theme.TEXT), "gamma": (theme.TEXT_DIM, theme.TEXT_DIM),
                  "white": (theme.TEXT, theme.TEXT)}
        for key in ("black", "white", "gamma"):
            fill, ring = styles[key]
            big = key in (self._drag, self._hover)
            rad = self.R_HANDLE + (1 if big else 0)
            p.setPen(QPen(QColor("#ffffff" if big else ring), 1.5))
            p.setBrush(QColor(fill))
            p.drawEllipse(QPointF(hx[key], ty), rad, rad)
        # axis: 0 and 255 under the ends; while a handle is held, its value under it
        f = p.font()
        f.setPixelSize(11)
        p.setFont(f)
        ay = ty + self.R_HANDLE + 2
        p.setPen(QColor(theme.TEXT_DIM))
        p.drawText(QRectF(r.left(), ay, 40, self.AXIS_H), Qt.AlignLeft | Qt.AlignVCenter, "0")
        p.drawText(QRectF(r.right() - 40, ay, 40, self.AXIS_H), Qt.AlignRight | Qt.AlignVCenter, "255")
        if self._drag is not None:
            c = self.win.lead()
            text = {"black": str(lv.black[c]), "white": str(lv.white[c]), "gamma": f"γ {lv.gamma[c]:.2f}"}[self._drag]
            box = QRectF(hx[self._drag] - 30, ay, 60, self.AXIS_H)
            box.moveLeft(min(max(box.left(), r.left() + 18), r.right() - 18 - box.width()))
            p.fillRect(box.adjusted(8, 0, -8, 0), QColor(theme.HUD_BG))
            p.setPen(QColor(theme.TEXT))
            p.drawText(box, Qt.AlignCenter, text)
        p.end()

    # mouse
    def _on_track(self, pos):
        r = self.plot()
        return abs(pos.y() - self.track_y()) <= 12 and r.left() - 8 <= pos.x() <= r.right() + 8

    def _nearest(self, pos):
        hx = self.handles()
        order = ("gamma", "white", "black") if pos.x() > hx["gamma"] else ("gamma", "black", "white")
        return min(order, key=lambda k: abs(hx[k] - pos.x()))       # ties: gamma, then the side clicked

    def _hit(self, pos):
        """The handle under the pointer, or None."""
        if not self._on_track(pos):
            return None
        best = self._nearest(pos)
        return best if abs(self.handles()[best] - pos.x()) <= 11 else None

    def mousePressEvent(self, e):
        e.accept()
        if e.button() != Qt.LeftButton or not self._on_track(e.position()):
            return
        hit = self._hit(e.position())
        self._drag = hit or self._nearest(e.position())             # on the track: the nearest handle jumps there
        self._start = self.win.levels.copy()
        if hit is None:
            self._move(e.position().x())
        self.update()

    def mouseDoubleClickEvent(self, e):
        e.accept()
        hit = self._hit(e.position())
        if hit is None:
            return
        self._drag = None
        self.win.put_back(hit)

    def mouseMoveEvent(self, e):
        if self._drag is None:
            hit = self._hit(e.position())
            if hit != self._hover:
                self._hover = hit
                self.update()
            return
        self._move(e.position().x())

    def _move(self, x):
        start, c = self._start, self.win.lead()
        v = min(max(self.v_of(x), 0), 255)
        if self._drag == "black":
            target = min(round(v), start.white[c] - 1)
        elif self._drag == "white":
            target = max(round(v), start.black[c] + 1)
        else:
            b, w = start.black[c], start.white[c]
            t = min(max((v - b) / (w - b), 0.5 ** GAMMA_MAX), 0.5 ** GAMMA_MIN)
            target = math.log(t) / math.log(0.5)
        self.win.levels = shift(start, self.win.selected(), c, self._drag, target)
        self.update()
        self.changed.emit()

    def mouseReleaseEvent(self, e):
        self._drag = self._start = None
        self.update()
        e.accept()

    def leaveEvent(self, e):
        if self._hover is not None and self._drag is None:
            self._hover = None
            self.update()


class _Chip(QPushButton):
    """A channel toggle: its letter in the channel's color, a soft fill of that color when picked."""

    def __init__(self, c):
        super().__init__(CHANNELS[c])
        self.c = c
        self.setCheckable(True)
        self.setChecked(True)
        self.setFixedSize(30, 24)
        self.setToolTip(f"{('Red', 'Green', 'Blue')[c]}\nPick to edit this channel")
        col = QColor(CHANNEL_COLORS[c])
        soft = f"rgba({col.red()}, {col.green()}, {col.blue()}, 38)"
        line = f"rgba({col.red()}, {col.green()}, {col.blue()}, 120)"
        theme.styled(
            self, f"QPushButton {{ min-height: 0; padding: 0; border-radius: 6px; font-weight: 600; font-size: 12px;"
            " background: transparent; border: 1px solid @BORDER_STRONG; color: @TEXT_DIM; }"
            "QPushButton:hover { color: @TEXT; border-color: @BORDER_HOVER; }"
            f"QPushButton:checked {{ background: {soft}; border-color: {line}; color: {col.name()}; }}")


class _Mixed:
    """A number field that can say "Mixed" (the picked channels differ): then its arrows move every
    picked channel by a step (`stepped`), and typing a number sets them all to it."""
    MIXED = "Mixed"

    def _init_mixed(self, lo, sentinel):
        self._lo, self._sentinel, self.mixed = lo, sentinel, False

    def set_shown(self, value, mixed):
        self.blockSignals(True)
        self.mixed = mixed
        if mixed:
            self.setSpecialValueText(self.MIXED)
            self.setMinimum(self._sentinel)
            self.setValue(self._sentinel)
        else:
            self.setSpecialValueText("")
            self.setMinimum(self._lo)
            self.setValue(value)
        self.blockSignals(False)

    def stepBy(self, n):
        if self.mixed:
            self.stepped.emit(n)
        else:
            super().stepBy(n)

    def stepEnabled(self):
        if self.mixed:
            return QAbstractSpinBox.StepUpEnabled | QAbstractSpinBox.StepDownEnabled
        return super().stepEnabled()


class _IntField(_Mixed, QSpinBox):
    stepped = Signal(int)

    def __init__(self, lo, hi):
        super().__init__()
        self.setRange(lo, hi)
        self._init_mixed(lo, lo - 1)


class _GammaField(_Mixed, QDoubleSpinBox):
    stepped = Signal(int)

    def __init__(self):
        super().__init__()
        self.setDecimals(2)
        self.setSingleStep(0.05)
        self.setRange(GAMMA_MIN, GAMMA_MAX)
        self._init_mixed(GAMMA_MIN, GAMMA_MIN - 0.05)


class _CornerGrip(QWidget):
    """The panel's resize grip: a small square in its bottom-right corner, the only place with a resize pointer
    (the panel itself keeps the plain arrow). Its strokes are painted by the panel."""

    def __init__(self, panel):
        super().__init__(panel)
        self.panel = panel
        self._start = None
        self.setFixedSize(panel.GRIP, panel.GRIP)
        self.setCursor(Qt.SizeFDiagCursor)
        self.setToolTip("Resize")

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._start = (e.globalPosition().toPoint(), self.panel.size())
        e.accept()

    def mouseMoveEvent(self, e):
        if self._start is not None:
            p0, s0 = self._start
            d = e.globalPosition().toPoint() - p0
            self.panel.resize_to(QSize(s0.width() + d.x(), s0.height() + d.y()))
        e.accept()

    def mouseReleaseEvent(self, e):
        if self._start is not None:
            self._start = None
            self.panel.resized.emit(self.panel.size())
        e.accept()


class DisplayPanel(QFrame):
    """The Display histograms panel: floats over the viewer beside the left toolbar (drag it by its top, resize it by
    its lower-right corner; the plain arrow pointer throughout), painted like the toolbars. Levels for the R, G and B channels: histogram, curve, black / gamma / white.
    `apply(levels)` is called on every change; `icc_on()` says whether ICC is in use (levels paused);
    `icc_off()` turns it off. `moved` gives its new place (viewer px) after a drag."""
    closed = Signal()
    moved = Signal(QPoint)
    resized = Signal(QSize)
    RADIUS = 10
    HEADER_H = 34
    GRIP_X = 13                          # the grip dots, left of the title
    GRIP = 16                            # the resize grip: this square in the bottom-right corner

    def __init__(self, parent, levels, apply, icc_on, data_dir, notify=None, icc_off=None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_NoSystemBackground)
        self.setFocusPolicy(Qt.ClickFocus)
        self.levels = levels.copy()
        self._apply, self._icc_on, self._icc_off = apply, icc_on, icc_off
        self._data_dir = Path(data_dir)
        self._notify = notify or (lambda *_a, **_k: None)
        self._sel = [True, True, True]
        self._grab = None
        self._built = False
        self.grip = _CornerGrip(self)                # bottom right: drag to resize (drawn in paintEvent)
        parent.installEventFilter(self)

        v = QVBoxLayout(self)
        v.setContentsMargins(26, 6, 8, 16)               # (16 below: room for the resize grip)
        v.setSpacing(10)

        head = QHBoxLayout()
        head.setSpacing(2)
        title = QLabel("DISPLAY HISTOGRAMS")
        title.setObjectName("sectionTitle")
        title.setAttribute(Qt.WA_TransparentForMouseEvents)         # the header drags the panel
        head.addWidget(title)
        head.addStretch(1)
        self.reset_button = QPushButton("Reset")
        self.reset_button.setObjectName("ghost")
        self.reset_button.setToolTip("Reset\nThe picked channels, back to as stored")
        self.reset_button.setStyleSheet("QPushButton { min-height: 24px; }")
        self.reset_button.clicked.connect(self.reset)
        head.addWidget(self.reset_button)
        self.more = self._icon_button("more", "More")
        self.more.clicked.connect(self._more_menu)
        head.addWidget(self.more)
        close = self._icon_button("close", "Close")
        close.clicked.connect(self.close_panel)
        head.addWidget(close)
        v.addLayout(head)

        self.note_row = QWidget()
        self.note_row.setObjectName("displayNote")
        self.note_row.setAttribute(Qt.WA_StyledBackground)
        theme.styled(self.note_row, "#displayNote { background: @WARN_TINT; border-radius: 6px; }")
        nr = QHBoxLayout(self.note_row)
        nr.setContentsMargins(10, 0, 2, 0)
        nr.setSpacing(8)
        self.note = QLabel("")
        theme.styled(self.note, "color: @WARN;")
        nr.addWidget(self.note, 1)
        self.icc_off_button = QPushButton("Turn off ICC")
        self.icc_off_button.setObjectName("ghost")
        self.icc_off_button.setStyleSheet("QPushButton { min-height: 24px; }")
        self.icc_off_button.clicked.connect(lambda: self._icc_off and self._icc_off())
        nr.addWidget(self.icc_off_button)
        self.note_row.setFixedHeight(30)
        nw = QHBoxLayout()
        nw.setContentsMargins(0, 0, 6, 0)
        nw.addWidget(self.note_row)
        v.addLayout(nw)

        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 6, 0)
        row.setSpacing(4)
        self.chips = []
        for c in range(3):
            b = _Chip(c)
            b.toggled.connect(lambda on, k=c: self._chip(k, on))
            row.addWidget(b)
            self.chips.append(b)
        row.addStretch(1)
        v.addLayout(row)

        self.view = CurveView(self)
        self.view.changed.connect(self._changed)
        cv = QHBoxLayout()
        cv.setContentsMargins(0, 0, 6, 0)
        cv.addWidget(self.view)
        v.addLayout(cv, 1)

        fields = QHBoxLayout()
        fields.setContentsMargins(0, 0, 6, 0)
        fields.setSpacing(6)

        def key(text):
            lb = QLabel(text)
            lb.setObjectName("kvKey")
            return lb
        self.black, self.gamma, self.white = _IntField(0, 254), _GammaField(), _IntField(1, 255)
        for name, w, tip in (("black", self.black, "Black\nThis value and below show as black"),
                             ("gamma", self.gamma, "Gamma\nBelow 1 brightens mid-tones, above 1 darkens them"),
                             ("white", self.white, "White\nThis value and above show as white")):
            w.setFixedWidth(72)
            w.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            w.setToolTip(tip)
            w.valueChanged.connect(lambda x, k=name: self._field(k, x))
            w.stepped.connect(lambda n, k=name: self._step(k, n))
        fields.addWidget(key("Black"))
        fields.addWidget(self.black)
        fields.addStretch(1)
        fields.addWidget(key("Gamma"))
        fields.addWidget(self.gamma)
        fields.addStretch(1)
        fields.addWidget(key("White"))
        fields.addWidget(self.white)
        v.addLayout(fields)
        self._sync()
        self.resize(400, self.sizeHint().height())     # the default size; drag the bottom-right corner to resize
        self._built = True

    def _icon_button(self, icon, tip):
        b = QToolButton()
        b.setObjectName("iconButton")
        b.setIcon(icons.icon(icon, 16, theme.TEXT_DIM, theme.TEXT, hover_color=theme.TEXT))
        b.setIconSize(QSize(16, 16))
        b.setToolTip(tip)
        return b

    # look
    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(QColor(theme.HUD_LINE), 1))
        p.setBrush(QColor(theme.HUD_BG))
        p.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), self.RADIUS, self.RADIUS)
        p.setPen(Qt.NoPen)                                   # grip: 2 x 3 dots, the panel moves from here
        p.setBrush(QColor(theme.TEXT_FAINT))
        cy = 6 + 12
        for dx in (0, 4):
            for dy in (-4, 0, 4):
                p.drawEllipse(QPointF(self.GRIP_X + dx, cy + dy), 1.1, 1.1)
        # resize grip, bottom right: two short diagonal strokes (as on the dialogs and the overview)
        p.setPen(QPen(QColor(theme.TEXT_DIM), 1.3, Qt.SolidLine, Qt.RoundCap))
        w, h = self.width(), self.height()
        for d in (5, 10):
            p.drawLine(QPointF(w - 4, h - 4 - d), QPointF(w - 4 - d, h - 4))
        p.end()

    # placing and dragging
    def place_beside(self, widget, margin=10):
        """Open against `widget`'s right edge (the left toolbar), level with its middle, inside the viewer."""
        par = self.parentWidget()
        top_left = widget.mapTo(par, QPoint(widget.width() + margin, 0))
        self.move(top_left.x(), top_left.y() + (widget.height() - self.height()) // 2)
        self._keep_inside()

    def place_at(self, pos):
        self.move(pos)
        self._keep_inside()

    def _keep_inside(self):
        par = self.parentWidget()
        m = 8
        x = max(m, min(self.x(), par.width() - self.width() - m))
        y = max(m, min(self.y(), par.height() - self.height() - m))
        if (x, y) != (self.x(), self.y()):
            self.move(x, y)

    def eventFilter(self, obj, ev):
        if obj is self.parentWidget() and ev.type() == ev.Type.Resize and self.isVisible():
            self._keep_inside()
        return False

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton and e.position().y() <= self.HEADER_H:
            self._grab = e.globalPosition().toPoint() - self.pos()
        e.accept()

    def mouseMoveEvent(self, e):
        if self._grab is not None:
            self.move(e.globalPosition().toPoint() - self._grab)
            self._keep_inside()
        e.accept()

    def mouseReleaseEvent(self, e):
        if self._grab is not None:
            self._grab = None
            self.moved.emit(self.pos())
        e.accept()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.grip.move(self.width() - self.GRIP, self.height() - self.GRIP)
        self.grip.raise_()

    def resize_to(self, size):
        """Resized by its grip: no smaller than the contents need, inside the viewer."""
        par, m = self.parentWidget(), 8
        lo = self.minimumSizeHint()
        self.resize(max(lo.width(), min(size.width(), par.width() - self.x() - m)),
                    max(lo.height(), min(size.height(), par.height() - self.y() - m)))

    def wheelEvent(self, e):
        e.accept()                               # never zooms the slide underneath

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Escape:
            self.close_panel()
        else:
            super().keyPressEvent(e)

    def close_panel(self):
        self.hide()
        self.closed.emit()

    # state
    def selected(self):
        return [c for c in range(3) if self._sel[c]] or [0, 1, 2]

    def lead(self):
        return self.selected()[0]

    def mixed(self, kind):
        """Whether the picked channels differ in `kind` ('black', 'gamma', 'white')."""
        vals = getattr(self.levels, kind)
        return len({vals[c] for c in self.selected()}) > 1

    def set_histogram(self, hist):
        self.view.hist = hist
        self.view.update()

    def set_levels(self, levels):
        """From outside (load, reset): show these levels, without applying them again."""
        self.levels = levels.copy()
        self._sync()

    def refresh_icc(self):
        """ICC in use: levels paused, everything grayed, a note with a way out; a change turns ICC off."""
        on = bool(self._icc_on())
        self.view.enabled_hist = not on
        self.note.setText("Paused while ICC is on" if on else "")
        if self.note_row.isHidden() == on:
            self.note_row.setVisible(on)
            if self._built:                              # taller / shorter by the note, the user's size kept
                dh = self.note_row.height() + self.layout().spacing()
                self.resize(self.width(), max(self.minimumSizeHint().height(), self.height() + (dh if on else -dh)))
            if self.isVisible():
                self._keep_inside()
        self.reset_button.setEnabled(any(
            (self.levels.black[c], self.levels.gamma[c], self.levels.white[c]) != (0, 1.0, 255) for c in self.selected()))
        self.view.update()

    def _chip(self, c, on):
        self._sel[c] = on
        if not any(self._sel):                   # never none: keep this one
            self.chips[c].blockSignals(True)
            self.chips[c].setChecked(True)
            self.chips[c].blockSignals(False)
            self._sel[c] = True
        self._sync()

    def _sync(self):
        c = self.lead()
        for kind, w in (("black", self.black), ("gamma", self.gamma), ("white", self.white)):
            w.set_shown(getattr(self.levels, kind)[c], self.mixed(kind))
        self.refresh_icc()

    def _field(self, kind, x):
        """A number typed or stepped in a field: every picked channel set to it."""
        w = getattr(self, kind)
        if w.mixed and x == w._sentinel:
            return
        c = self.lead()
        if kind == "black":
            x = min(x, min(self.levels.white[k] for k in self.selected()) - 1)
        if kind == "white":
            x = max(x, max(self.levels.black[k] for k in self.selected()) + 1)
        self.levels.set(self.selected(), **{kind: x})
        self._changed()

    def _step(self, kind, n):
        """An arrow on a "Mixed" field: every picked channel moved by one step, keeping their differences."""
        c = self.lead()
        cur = getattr(self.levels, kind)[c]
        target = cur + n * (0.05 if kind == "gamma" else 1)
        if kind == "gamma":
            target = max(target, GAMMA_MIN)
        self.levels = shift(self.levels, self.selected(), c, kind, target)
        self._changed()

    def put_back(self, kind):
        """A handle double-clicked: its value back to the default on the picked channels."""
        self.levels.set(self.selected(), **{kind: DEFAULTS[kind]})
        self._changed()

    def _changed(self):
        self._sync()
        self._apply(self.levels.copy())

    def _set_log(self, on):
        self.view.log = on
        self.view.update()

    def saved_files(self, limit=12):
        """Saved settings files, newest first."""
        folder = settings_folder(self._data_dir)
        try:
            files = sorted(folder.glob("*.json"), key=lambda f: f.stat().st_mtime, reverse=True)
        except OSError:
            files = []
        return files[:limit]

    def _more_menu(self):
        from PySide6.QtWidgets import QMenu
        m = QMenu(self)
        g = self.levels.gamma[self.lead()]
        for val in (0.45, 1.0):
            a = m.addAction(f"Gamma {val:g}" if val != 1 else "Gamma 1.0", lambda vv=val: self._field("gamma", vv))
            a.setCheckable(True)
            a.setChecked(not self.mixed("gamma") and abs(g - val) < 1e-9)
        m.addSeparator()
        a = m.addAction("Log scale histogram", lambda: self._set_log(not self.view.log))
        a.setCheckable(True)
        a.setChecked(self.view.log)
        m.addSeparator()
        m.addAction("Save settings…", self.save_dialog)
        load = m.addMenu("Load settings")
        files = self.saved_files()
        for f in files:
            load.addAction(f.stem, lambda ff=f: self.load_path(ff))
        if files:
            load.addSeparator()
        load.addAction("From file…", self.load_dialog)
        m.addSeparator()
        m.addAction("Reset all channels", self.reset_all).setEnabled(not self.levels.is_identity())
        m.ensurePolished()
        w = m.sizeHint().width()                                     # right edges lined up: stays over the panel
        m.exec(self.more.mapToGlobal(QPoint(self.more.width() - w, self.more.height() + 2)))

    # actions
    def reset(self):
        """The picked channels back to as stored."""
        self.levels.set(self.selected(), **DEFAULTS)
        self._changed()

    def reset_all(self):
        self.levels = Levels()
        self._changed()

    def save_dialog(self):
        folder = settings_folder(self._data_dir)
        folder.mkdir(parents=True, exist_ok=True)
        path, _ = QFileDialog.getSaveFileName(self, "Save display settings", str(folder / "display.json"),
                                              "Display settings (*.json)")
        if path:
            save_file(self.levels, path)
            self._notify(f"Display settings saved: {Path(path).stem}")

    def load_dialog(self):
        folder = settings_folder(self._data_dir)
        folder.mkdir(parents=True, exist_ok=True)
        path, _ = QFileDialog.getOpenFileName(self, "Load display settings", str(folder), "Display settings (*.json)")
        if path:
            self.load_path(path)

    def load_path(self, path):
        try:
            self.levels = load_file(path)
        except Exception as e:
            self._notify(f"Couldn't read {Path(path).name}: {e}")
            return
        self._changed()
        self._notify(f"Display settings loaded: {Path(path).stem}")

class DisplayControls:
    """The main window's color profile (ICC) and display levels: the two buttons on the left toolbar, the
    Display panel, the levels remembered between sessions, and the rule that they are exclusive (levels in use:
    ICC off; ICC on: levels paused). A mixin of app.MainWindow, which makes the buttons (icc_button,
    levels_button) and has the viewer, the open slide (active) and notify."""

    # ---------------------------------------------------------- color profile (ICC)
    def _toggle_icc(self, on):
        """Color-correct slides with their ICC profile (all slides that have one), or show them as stored."""
        self.viewer.set_icc(on)
        self._refresh_icc()
        if hasattr(self, "levels"):
            self._refresh_levels()
        s = self.active
        if s is not None and getattr(s, "is_real", False):
            if s.has_icc():
                self.notify(f"Color profile {'on' if on else 'off'}: {self._profile_name(s)}")
            else:
                self.notify("No color profile. Right-click to load one")

    @staticmethod
    def _profile_name(s):
        return "loaded profile" if s.user_profile is not None else (s.icc_name or "embedded profile")

    def _refresh_icc(self):
        """Tooltip for the open slide's profile."""
        s = self.active
        on = self.icc_button.isChecked()
        if s is None or not getattr(s, "is_real", False):
            tip = "Color profile (ICC)"
        elif s.has_icc():
            tip = f"Color profile (ICC)\n{'On' if on else 'Off'}: {self._profile_name(s)} → sRGB. Right-click: load another"
        else:
            tip = "Color profile (ICC)\nThis slide has none. Right-click: load one"
        self.icc_button.setToolTip(tip)
        none = s is not None and getattr(s, "is_real", False) and not s.has_icc()
        b = self.icc_button
        b.setIcon(self._icc_icons[1 if none else 0])
        b.set_inert(none)          # nothing to switch: no hover, clicks do nothing (right-click still loads one)
        if b.property("noProfile") != none:
            b.setProperty("noProfile", none)
            b.style().unpolish(b)
            b.style().polish(b)

    # ---------------------------------------------------------- display levels
    LEVELS_TIP = "Display histograms\nBrightness, contrast, gamma. Right-click: reset"

    def _init_levels(self):
        """Display levels as last left (they stay until reset). In use, they start with ICC off."""
        self.levels = Levels()
        self.display_window = getattr(self, "display_window", None)
        raw = dialogs.settings().value("display/levels", "")
        if raw:
            try:
                import json
                self.levels = Levels.from_dict(json.loads(str(raw)))
            except Exception:
                self.levels = Levels()
        if not self.levels.is_identity():
            self._set_icc_quietly(False)
        self._refresh_levels()
        if str(dialogs.settings().value("display/panel_open", "false")).lower() in ("true", "1"):
            QTimer.singleShot(0, lambda: self.levels_button.setChecked(True))   # open again, once laid out

    def _set_icc_quietly(self, on):
        """Switch ICC without its message (levels and ICC are exclusive)."""
        b = self.icc_button
        b.blockSignals(True)
        b.setChecked(on)
        b.blockSignals(False)
        self.viewer.set_icc(on)
        self._refresh_icc()

    def icc_in_use(self):
        s = self.active
        return self.icc_button.isChecked() and s is not None and getattr(s, "is_real", False) and s.has_icc()

    def set_levels(self, levels, store=True):
        """New display levels (from the Display window, Reset or a loaded file). Not the identity: ICC goes off."""
        self.levels = levels.copy()
        if not levels.is_identity() and self.icc_button.isChecked():
            had = self.icc_in_use()
            self._set_icc_quietly(False)
            if had:
                self.notify("ICC off while display levels are in use")
        if store:
            import json
            dialogs.settings().setValue("display/levels", json.dumps(self.levels.to_dict()))
        self._refresh_levels()

    def reset_levels(self):
        self.set_levels(Levels())
        if self.display_window is not None:
            self.display_window.set_levels(self.levels)
        self.notify("Display levels reset")

    def levels_menu_entries(self):
        return [("Reset", self.reset_levels, not self.levels.is_identity())]

    def _refresh_levels(self):
        """Show the levels unless ICC is in use (then they are paused); the button amber while they show."""
        paused = self.icc_in_use()
        shown = not self.levels.is_identity() and not paused
        self.viewer.set_levels(self.levels if shown else None)
        b = self.levels_button
        b.setIcon(self._levels_icons[1 if shown else 2 if paused and not self.levels.is_identity() else 0])
        if b.property("inUse") != shown:          # amber tint while levels show, like ICC's green
            b.setProperty("inUse", shown)
            b.style().unpolish(b)
            b.style().polish(b)
        tip = self.LEVELS_TIP
        if not self.levels.is_identity():
            tip += "\nPaused: ICC on" if paused else "\nIn use"
        b.setToolTip(tip)
        w = self.display_window
        if w is not None:
            w.refresh_icc()
            s = self.active
            w.set_histogram(self._slide_histogram(s))

    def _slide_histogram(self, s):
        """R, G, B histogram of the open slide's stored pixels (its thumbnail), cached on the slide."""
        if s is None or not getattr(s, "is_real", False):
            return None
        h = getattr(s, "_display_hist", None)
        if h is None:
            img = getattr(s, "thumb_image", None)
            if img is None:
                s.thumb_pixmap(False)                    # loads the previews
                img = getattr(s, "thumb_image", None)
            h = histogram(img)
            if h is not None:
                s._display_hist = h
        return h

    def _toggle_display_window(self, on):
        """The Display panel: floats over the viewer beside the left toolbar, opened and closed by its button."""
        if on:
            first = self.display_window is None
            if first:
                self.display_window = DisplayPanel(
                    self.viewer, self.levels, self.set_levels, self.icc_in_use, anno.data_dir(), self.notify,
                    icc_off=lambda: self.icc_button.setChecked(False))
                self.display_window.closed.connect(lambda: self.levels_button.setChecked(False))
                self.display_window.moved.connect(
                    lambda pos: dialogs.settings().setValue("display/panel_pos", f"{pos.x()},{pos.y()}"))
                self.display_window.resized.connect(
                    lambda sz: dialogs.settings().setValue("display/panel_size", f"{sz.width()},{sz.height()}"))
            w = self.display_window
            w.set_levels(self.levels)
            w.set_histogram(self._slide_histogram(self.active))
            if first:                                 # the size it was left at, if resized
                saved = str(dialogs.settings().value("display/panel_size", "") or "")
                try:
                    sw, sh = (int(v) for v in saved.split(","))
                    w.resize_to(QSize(sw, sh))
                except ValueError:
                    pass
            if first:                                 # where it was left, else beside the left toolbar
                saved = str(dialogs.settings().value("display/panel_pos", "") or "")
                try:
                    x, y = (int(v) for v in saved.split(","))
                    w.place_at(QPoint(x, y))
                except ValueError:
                    w.place_beside(self.levels_button.parentWidget())
            w.show()
            w.raise_()
        elif self.display_window is not None and self.display_window.isVisible():
            self.display_window.hide()
        dialogs.settings().setValue("display/panel_open", bool(on))

    def icc_menu_entries(self):
        s = self.active
        real = s is not None and getattr(s, "is_real", False)
        entries = [("Load profile file…", self.load_icc_profile, real)]
        if real and s.user_profile is not None:
            entries.append(("Use the slide's own profile" if s.icc_profile is not None else "Remove loaded profile",
                            lambda: self.set_slide_profile(None)))
        entries += [None, ("Display: sRGB", None, False)]
        return entries

    def load_icc_profile(self, path=None):
        """Use an ICC profile file for the open slide (for scanners that don't embed one)."""
        if path is None:
            from . import dialogs
            path = dialogs.open_file(self, "Load color profile", "icc", "ICC profiles (*.icc *.icm);;All files (*)")
        if path:
            self.set_slide_profile(path)

    def set_slide_profile(self, path):
        s = self.active
        try:
            s.set_user_profile(path)
        except Exception as e:
            self.notify(f"Can't use that profile: {e}", 8000)
            return
        wsi.TILES.drop(s, icc=True)              # color-corrected tiles were made with the old profile
        self.viewer.set_icc(self.icc_button.isChecked())
        self._refresh_icc()
        self._refresh_levels()
        self.notify(f"Color profile: {self._profile_name(s)}" if s.has_icc() else "Color profile removed")
