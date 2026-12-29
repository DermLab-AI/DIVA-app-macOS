"""What is drawn over the slide besides annotations: detected cells (DetectionLayer) and analysis results
(ResultLayer), each a QGraphicsItem drawn on the GPU when it can."""

import numpy as np

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QGraphicsItem

from . import gpu as gpu_mod
from .cells import UNASSIGNED, UNASSIGNED_COLOR
from .slide_item import SLIDE_H, SLIDE_W


class DetectionLayer(QGraphicsItem):
    """The slide's cells (a cells.CellSet) drawn on the CPU, only when the GPU layer isn't drawing (it
    draws them itself, see gpu.py): dots for the cells in view, or the zoomed-out picture of counts."""
    MAX_DOTS = 40_000              # more cells than this in view: the picture instead (CPU drawing is slow)

    def __init__(self, viewer):
        super().__init__()
        self.viewer = viewer
        self.setFlag(QGraphicsItem.ItemUsesExtendedStyleOption, True)
        self.rect = QRectF(0, 0, SLIDE_W, SLIDE_H)
        self._pic = None           # (picture version, QImage)

    def set_rect(self, rect):
        self.prepareGeometryChange()
        self.rect = QRectF(rect)

    def boundingRect(self):
        return self.rect

    def paint(self, painter, option, widget=None):
        v = self.viewer
        cs = v.cells
        if cs is None or v.gpu_active() or not len(cs):
            return
        scale = painter.worldTransform().m11() or 1.0
        raw = v.CELL_RADIUS_UM / (cs.mpp or 0.25) * scale
        exposed = option.exposedRect
        idx = cs._rows_in(exposed.left(), exposed.top(), exposed.right(), exposed.bottom())
        dev = scale * (widget.devicePixelRatioF() if widget is not None else 1.0)
        if raw * dev / scale < gpu_mod.GpuSlideLayer.DOTS_FROM or len(idx) > self.MAX_DOTS:   # zoomed out: the picture
            levels = cs.count_levels(v.cell_threshold)
            lv = next((i for i, (_im, g) in enumerate(levels) if g * dev >= gpu_mod.GpuSlideLayer.PIC_SQUARE_PX),
                      len(levels) - 1)
            img, g = levels[lv]
            if self._pic is None or self._pic[0] != (id(cs), cs.picture_version, lv):
                qi = QImage(img.data, img.shape[1], img.shape[0], img.shape[1] * 4,
                            QImage.Format_RGBA8888_Premultiplied).copy()
                self._pic = ((id(cs), cs.picture_version, lv), qi)
            painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
            painter.drawImage(QRectF(0, 0, img.shape[1] * g, img.shape[0] * g), self._pic[1])
            return
        idx = idx[cs.shown(idx, v.cell_threshold)]
        r = gpu_mod.dot_radius_px(v.CELL_RADIUS_UM, v.CELL_MIN_DIAMETER_UM, cs.mpp or 0.25, scale) / scale
        outline = QPen(QColor(0, 0, 0, 170), 1)
        outline.setCosmetic(True)
        painter.setPen(outline)
        d = cs.data
        sel = set(v.cell_selection.tolist()) if len(v.cell_selection) else ()
        colors = {k: QColor(c[1]) for k, c in enumerate(cs.classes)}
        colors[UNASSIGNED] = QColor(UNASSIGNED_COLOR)
        brushes = {k: QBrush(color) for k, color in colors.items()}
        rings = None if v.cell_fill else {k: QPen(color, 2) for k, color in colors.items()}
        for p in rings.values() if rings is not None else ():
            p.setCosmetic(True)
        for i, x, y, c in zip(idx.tolist(), d["x"][idx].tolist(), d["y"][idx].tolist(), d["cls"][idx].tolist()):
            if i in sel:
                painter.setPen(outline)
                painter.setBrush(Qt.white)
                painter.drawEllipse(QPointF(x, y), r * 1.7, r * 1.7)
            if rings is None:
                painter.setPen(outline)
                painter.setBrush(brushes.get(c, brushes[UNASSIGNED]))
            else:
                painter.setPen(rings.get(c, rings[UNASSIGNED]))
                painter.setBrush(Qt.NoBrush)
            painter.drawEllipse(QPointF(x, y), r, r)


class ResultLayer(QGraphicsItem):
    """An analysis result over the slide: its picture (an area or PCA run) or its nuclei (a nucleus run), drawn on
    the CPU only when the GPU layer isn't drawing (it draws them itself, see gpu.py); and, always, the dashed
    outline of the objects selected in the Review tab."""
    MAX_DOTS = 40_000

    def __init__(self, viewer):
        super().__init__()
        self.viewer = viewer
        self.setFlag(QGraphicsItem.ItemUsesExtendedStyleOption, True)
        self.rect = QRectF(0, 0, SLIDE_W, SLIDE_H)
        self.image = None           # QImage (premultiplied RGBA), and its rectangle on the slide
        self.target = QRectF()
        self.points = None          # a nucleus run: (x, y) float32 arrays, level-0 px
        self.color = QColor("#4fc3c8")
        self.point_classes = None
        self.point_colors = []
        self.outline = []           # QPainterPaths of the selected objects
        self.region = []            # QPainterPaths of a measured region (a Quantify row), results shown or not

    def set_rect(self, rect):
        self.prepareGeometryChange()
        self.rect = QRectF(rect)

    def boundingRect(self):
        return self.rect

    def paint(self, painter, option, widget=None):
        v = self.viewer
        self._draw_outline(painter, self.region)
        if not v.result_shown:
            return
        if not v.gpu_active():
            painter.save()
            painter.setOpacity(v.result_opacity)
            if self.image is not None:
                # crisp squares when enlarged (one per backbone token), smooth only when shrunk
                enlarged = painter.worldTransform().m11() * self.target.width() >= self.image.width()
                painter.setRenderHint(QPainter.SmoothPixmapTransform, not enlarged)
                painter.drawImage(self.target, self.image)
            if self.points is not None:
                x, y = self.points
                e = option.exposedRect
                k = np.flatnonzero((x >= e.left()) & (x <= e.right()) & (y >= e.top()) & (y <= e.bottom()))
                scale = painter.worldTransform().m11() or 1.0
                r = gpu_mod.dot_radius_px(v.CELL_RADIUS_UM * 0.75, v.CELL_MIN_DIAMETER_UM,
                                          (v.slide.mpp if v.slide is not None else None) or 0.25, scale) / scale
                painter.setPen(Qt.NoPen)
                k = k[:self.MAX_DOTS]
                groups = self.point_classes
                for i, color in enumerate(self.point_colors or [self.color]):
                    picked = k if groups is None else k[groups[k] == i]
                    painter.setBrush(color)
                    for xx, yy in zip(x[picked].tolist(), y[picked].tolist()):
                        painter.drawEllipse(QPointF(xx, yy), r, r)
            painter.restore()
        self._draw_outline(painter, self.outline)

    @staticmethod
    def _draw_outline(painter, paths):
        if not paths:
            return
        painter.setRenderHint(QPainter.Antialiasing, True)
        for col_, w in ((QColor(0, 0, 0, 200), 5.0), (QColor("#fefefe"), 2.4)):
            pen = QPen(col_, w, Qt.SolidLine)
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.setBrush(Qt.NoBrush)
            for path in paths:
                painter.drawPath(path)
