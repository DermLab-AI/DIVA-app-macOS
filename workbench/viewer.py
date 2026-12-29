"""Whole-slide viewer.

Slides (slides.RealSlide) are drawn tile by tile at the pyramid level that matches
the zoom, with a coarser level or the thumbnail underneath while sharper tiles load.
Scene coordinates are the slide's level-0 pixels.
"""
import math
import time

import numpy as np

from PySide6.QtCore import (QEasingCurve, QEvent, QPoint, QPointF, QRectF, QSizeF, Qt, QTimer, QVariantAnimation,
                            Signal)
from PySide6.QtGui import (QColor, QCursor, QFont, QImage, QMouseEvent, QPainter, QPainterPath, QPen, QPixmap,
                           QPolygonF, QTransform)
from PySide6.QtWidgets import QAbstractButton, QAbstractSpinBox, QApplication, QComboBox, QLineEdit, QPlainTextEdit, QTextEdit
from PySide6.QtWidgets import QGraphicsScene, QGraphicsView

import shapely
import shapely.affinity

from . import sessionlog
from . import annotations as anno, gpu as gpu_mod, icons, linked, slides as wsi, theme
from .annotation_item import AnnotationItem, geom_path, thin_outline
from .overlay_layers import DetectionLayer, ResultLayer
from .slide_item import SLIDE_H, SLIDE_W, TiledSlideItem
from .ruler_tool import RulerTool
from .wand_tool import WandTool, _wand_warm_up

BASE_MAG = 20.0          # magnification when a slide doesn't say
MAX_MAG = 500.0            # highest magnification the viewer zooms to
MIN_MAG = 0.2              # lowest (or less, when that is what fits the whole slide)
MARGIN = 4                 # gap between floating overlays and the viewer edge
LABEL_SIZE = 104           # slide-label sticker, upper left; default size
LABEL_MIN, LABEL_MAX = 72, 260
MINIMAP_W = 150            # overview (minimap), upper right; default width (resizable 84-480)
MINIMAP_MIN, MINIMAP_MAX = 84, 480
TUNE_TAG_W, TUNE_TAG_H = 226, 28   # Live Preview tab, attached to the top of the box
SCALEBAR_H = 40             # same height as the bottom toolbar
RADIUS = 10                # corner radius shared by every floating element
TUNE_PX = 260              # Live Preview box: a square of this many screen px, fixed in the viewer
TOOL_SIZES = {"brush": 25, "wand": 15}   # brush / wand size, unitless 1-100


def tool_px(size):
    """On-screen diameter for a unitless brush or wand size (1-100)."""
    return 2 + size * 1.6
OVERVIEW_PAD = 2           # thin dark border around the overview image
OVERVIEW_MAX_ASPECT = 1.3  # the overview is at most this many times taller than wide


# The slide library's top-level folders (a folder shows its own slides plus those of all its subfolders).
# Filled in place when the main window opens the library (library.py); it is saved in DIVA's database.
DATABASE = []


def folder_slides(node):
    out = list(node.get("slides", []))
    for child in node.get("children", []):
        out.extend(folder_slides(child))
    return out


def _alpha(color, a):
    c = QColor(color)
    c.setAlpha(a)
    return c


# ---------------------------------------------------------------- tool cursors
def _outlined(p, draw):
    """Draw a cursor shape twice: dark outline, then white, so it shows on any tissue."""
    for col, w in ((QColor(0, 0, 0, 170), 3.0), (QColor(255, 255, 255), 1.3)):
        pen = QPen(col, w)
        pen.setCapStyle(Qt.RoundCap)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        draw(p)


def crosshair_cursor(minus=False):
    """The drawing tools' pointer: a crosshair; with `minus`, a minus badge at its lower right (Alt: cut)."""
    pm = QPixmap(64, 64)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.scale(2, 2)
    c = 16

    def draw(p):
        for a, b in (((c, 3), (c, c - 4)), ((c, c + 4), (c, 29)), ((3, c), (c - 4, c)), ((c + 4, c), (29, c))):
            p.drawLine(QPointF(*a), QPointF(*b))
    _outlined(p, draw)
    if minus:
        bx = by = 25.0
        p.setPen(QPen(QColor(255, 255, 255, 235), 1.0))
        p.setBrush(QColor(0, 0, 0, 215))
        p.drawEllipse(QPointF(bx, by), 6.0, 6.0)
        p.setPen(QPen(QColor(255, 255, 255), 1.8, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(QPointF(bx - 3.4, by), QPointF(bx + 3.4, by))
    p.end()
    pm.setDevicePixelRatio(2)
    return QCursor(pm, 16, 16)


BADGE = 14                  # px: the tool's own icon beside a brush pointer (which tool is on, at a glance)


def circle_cursor(diameter, dashed=False, minus=False, badge=None):
    """A brush pointer: the brush circle (white over a dark edge; dashed for the wand), a small crosshair
    at its center (the exact point), and beside the circle, at its lower right, a badge saying which tool
    this is: the tool's own toolbar icon (`badge`, an icon name), or with `minus` a minus sign (the
    wand's subtract). The badge keeps a brush pointer from reading as just "a circle with a dot"."""
    d = int(max(4, min(170, diameter)))
    extra = 2 * (BADGE + 6) if (badge or minus) else 0
    size = d + 8 + extra
    pm = QPixmap(size * 2, size * 2)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.scale(2, 2)
    c = size / 2
    for col, w in ((QColor(0, 0, 0, 150), 3.0), (QColor(255, 255, 255, 235), 1.2)):
        pen = QPen(col, w)
        if dashed and w < 2:
            pen.setDashPattern([3, 3])
        p.setPen(pen)
        p.drawEllipse(QPointF(c, c), d / 2, d / 2)
    arm = min(3.5, max(2.0, d / 2 - 3))         # the center: a small crosshair, white over dark
    for col, w in ((QColor(0, 0, 0, 170), 2.6), (QColor(255, 255, 255), 1.0)):
        p.setPen(QPen(col, w, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(QPointF(c - arm, c), QPointF(c + arm, c))
        p.drawLine(QPointF(c, c - arm), QPointF(c, c + arm))
    if badge or minus:                          # at the circle's lower right, just outside it
        bx = by = c + d / 2 * 0.7071 + BADGE / 2 + 2
        p.setPen(QPen(QColor(255, 255, 255, 235), 1.0))
        p.setBrush(QColor(0, 0, 0, 215))
        p.drawEllipse(QPointF(bx, by), BADGE / 2 + 1.5, BADGE / 2 + 1.5)
        if minus:
            p.setPen(QPen(QColor(255, 255, 255), 1.8, Qt.SolidLine, Qt.RoundCap))
            p.drawLine(QPointF(bx - 3.8, by), QPointF(bx + 3.8, by))
        else:
            s = BADGE - 3
            p.drawPixmap(QPointF(bx - s / 2, by - s / 2), icons.pixmap(badge, "#ffffff", s, stroke="2.2"))
    p.end()
    pm.setDevicePixelRatio(2)
    return QCursor(pm, int(c), int(c))


def zoom_cursor():
    base = icons.pixmap("zoom_in", "#000000", 24, stroke="4")
    top = icons.pixmap("zoom_in", "#ffffff", 24, stroke="1.75")
    pm = QPixmap(base.size())
    pm.setDevicePixelRatio(base.devicePixelRatio())
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.drawPixmap(0, 0, base)
    p.drawPixmap(0, 0, top)
    p.end()
    return QCursor(pm, 10, 10)


DRAW_TOOLS = {"rect": "rectangle", "oval": "ellipse", "poly": "polygon", "freehand": "freehand"}
CLOSE_PX = 9                # a polygon closes when you click this close to its first corner (screen px)
MIN_SHAPE_PX = 3            # shapes smaller than this on screen are ignored (a stray click)


def draw_crosshair(painter, p, arm=11.0):
    """The linked crosshair (registered slides): where the mouse is in another pane; dark under white, so it
    shows on any tissue."""
    for col, w in ((QColor(0, 0, 0, 150), 3.0), (QColor(255, 255, 255, 235), 1.3)):
        pen = QPen(col, w)
        pen.setCapStyle(Qt.RoundCap)
        painter.setPen(pen)
        painter.drawLine(QPointF(p.x() - arm, p.y()), QPointF(p.x() - 3, p.y()))
        painter.drawLine(QPointF(p.x() + 3, p.y()), QPointF(p.x() + arm, p.y()))
        painter.drawLine(QPointF(p.x(), p.y() - arm), QPointF(p.x(), p.y() - 3))
        painter.drawLine(QPointF(p.x(), p.y() + 3), QPointF(p.x(), p.y() + arm))


def _windows_button_down():
    """Whether Windows has a mouse button down now, whoever gets the event."""
    try:
        import ctypes
        u = ctypes.windll.user32
        return bool((u.GetAsyncKeyState(1) | u.GetAsyncKeyState(2)) & 0x8000)
    except Exception:
        return False


class SlideViewer(WandTool, RulerTool, QGraphicsView):
    zoomChanged = Signal(float)                 # magnification (x)
    cursorMoved = Signal(float, float)          # µm
    tuningChanged = Signal(dict)
    tuningClosed = Signal()        # the Live Preview's × was clicked
    zoomLockChanged = Signal(bool)  # the zoom locked (True) or free again (False)
    doubleZoomed = Signal()        # a double-click is about to zoom: its first click wasn't meant as one
    zoomRefused = Signal()         # a zoom asked for while the zoom is locked (the Live Preview shows a model)
    overviewChanged = Signal()     # the overview was resized or shown/hidden
    annotationDrawn = Signal(object, str)   # a finished shape (shapely geometry, slide px) and its kind
    # Select tool: a click at slide (x, y) with a pick tolerance in slide px and the keyboard modifiers;
    # the selection dragged by (dx, dy) slide px; a right-click (x, y, tolerance, global position); Esc
    shapeClicked = Signal(float, float, float, object)
    selectionMoved = Signal(float, float)
    cellGrabbed = Signal(int)                  # the Select tool starts dragging this cell (it wasn't selected)
    shapeMenuRequested = Signal(float, float, float, object)
    selectionCleared = Signal()
    lassoDrawn = Signal(object, object)        # Lasso tool: the loop (shapely polygon, slide px), modifiers
    # Wand: a stroke's shape, twice: first with the quick edge (final False, at once), then with the exact edge
    # (final True). A dict: op "add" (a new shape), "grow" (added to the last wand shape) or "cut" (Alt: taken out
    # of it), geom (slide px), target (layer index, Annotation) for grow / cut, before (that shape's geometry at
    # the press), final, and stroke (a dict the same for both, for the receiver's own notes)
    wandShape = Signal(object)
    wandMessage = Signal(str)                  # a short message for the bottom row (nothing to subtract from)
    shapeCut = Signal(object)                  # Alt + a drawing tool: this shape (slide px) is cut out of the layer
    shapeReshaped = Signal(int, object, object)  # freehand from a shape's edge to its edge: layer, shape, new geometry
    cellPointed = Signal(float, float)         # Cell point tool: a click at slide (x, y)
    cellPressed = Signal(float, float)         # ... its press, before the release: show what the click will do
    cellPressCancelled = Signal()              # ... it became a pan: take that back
    cellBrushStarted = Signal()
    cellBrushMoved = Signal(float, float, float, float, float)
    cellBrushFinished = Signal()
    cellBrushCancelled = Signal()   # the press became a left + right pan: take back what it painted
    CHORD_S = 0.35                  # the second button this soon after the first: they were one gesture
    itemMenuRequested = Signal(float, float, float, object)   # right-click with another tool: the menu of what's there
    RIGHT_DRAG_PX = 4               # a right press that moves this far is a pan; less is a right-click
    paneActivated = Signal(object)             # registered slides: another pane was clicked (its slide)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setRenderHints(QPainter.Antialiasing)      # no image smoothing: pixels stay crisp
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorViewCenter)
        self.setViewportUpdateMode(QGraphicsView.FullViewportUpdate)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setMouseTracking(True)
        self.setFrameShape(QGraphicsView.NoFrame)
        self.scene().setSceneRect(QRectF(-400, -400, SLIDE_W + 800, SLIDE_H + 800))

        self.tile_item = TiledSlideItem()
        self.scene().addItem(self.tile_item)
        self.min_scale, self.max_scale = self.MIN_SCALE, self.MAX_SCALE

        self.detections = DetectionLayer(self)
        self.detections.setZValue(5)
        self.scene().addItem(self.detections)
        self.cells = None               # the slide's cells (cells.CellSet), drawn by the GPU layer (CPU: above)
        self.cells_shown = True         # the left toolbar's Detected cells button
        self.cell_threshold = 0.0       # cells below this probability are hidden
        self.cell_selection = np.zeros(0, np.int64)     # selected cells (rows of the cell set)

        self.annotations = AnnotationItem(self.tile_item)
        self.annotations.setZValue(4)
        self.scene().addItem(self.annotations)
        self.results = ResultLayer(self)            # an analysis result (feature map), under the annotations
        self.results.setZValue(3)
        self.scene().addItem(self.results)
        self.result = None              # {"image": (h, w, 4) uint8, "px": slide px per pixel, "name": ...} or None
        self.result_shown = False       # the left toolbar's Analysis results button
        self.result_opacity = 0.7
        self.cell_fill = True           # cells as filled discs, else rings (set_fill)
        self._sketch = None             # the shape being drawn: tool, corners (slide px), pointer

        # the box moved or changed: the Live Preview redraws its model once movement settles
        self._tune_timer = QTimer(self, singleShot=True, interval=120, timeout=self._emit_tuning)
        self._wand_prep = None      # the view prepared for the wand ahead of a press (see _wand_prepare)
        self._wand_jobs = []        # finished strokes whose outline is being worked out, oldest first (finish_wand)
        self._wand_queue = []       # strokes let go while queued behind one of those (see _wand_press)
        self._wand_preview_timer = QTimer(self, interval=15, timeout=self._wand_refresh)   # shows the newest preview
        self._wand_done_timer = QTimer(self, interval=30, timeout=self._wand_check_done)
        self._wand_prep_timer = QTimer(self, singleShot=True, interval=200, timeout=self._wand_prepare)
        self.tuning_visible = False     # the Live Preview box is off until toggled on
        self.tune_px = TUNE_PX          # its side in screen px (bigger while it previews an AI model)
        self.lp_image = None            # an AI model's preview in the box: QImage over the slide rect lp_rect
        self.lp_rect = None
        self.lp_note = ""               # a line shown in the box (what it previews, or why it shows nothing)
        self.lp_snap = False            # the box shows an AI model (at the model's resolution)
        self.zoom_lock = None           # screen px per slide px the view is held at (the Live Preview), or None
        self._cell_hint = None          # (slide px per cell, text): the Train tab's size preview
        self.lp_pos = QPointF(0, 0)     # its top-left in viewport px; it stays put while you pan
        self.tool_sizes = dict(TOOL_SIZES)
        self.show_label = True
        self.label_size = LABEL_SIZE
        self._lbl_hover = False

        self.slide = None
        self.show_minimap = True
        self.minimap_w = MINIMAP_W
        self._mm_cache = None       # (slide id, width, pixmap)
        self._drag = None           # active overview interaction
        self._chord = None          # left + right held: panning, whatever the tool (last pointer position)
        self._chord_rest = QPointF(0, 0)   # sub-pixel remainder of that pan
        self._chord_used = False    # a left + right pan happened: its right button release is not a right-click
        self._lasso = None          # Lasso tool: the loop being drawn [slide points], and the keys held
        self._brush_pos = None
        self._cell_press = None     # when the brush or cell point tool was last pressed
        self._rpress = None         # where the right button went down, until it becomes a pan or comes up
        self._space = False         # Space is held: moving the pointer pans (a button held too, or not)
        self._space_at = None       # ... where the pointer last was, with no button down
        self._space_log = None      # ... what reached the slide meanwhile (for the session log)
        self._space_timer = QTimer(self, interval=250, timeout=self._space_sample)      # ... quarter by quarter
        self._press_log = None      # a button is down on the slide: where, since when, how far it went
        self._after = None          # ... and for a few seconds after Space is let go (_after_sample)
        self._after_timer = QTimer(self, interval=50, timeout=self._after_sample)
        self._cell_grab = None      # the Select tool pressed this cell, not selected yet: a drag moves it
        self._second_press = False  # the press was a double-click's: it can drag, but doesn't pick again
        QApplication.instance().installEventFilter(self)
        self._wand = None           # Wand tool: the stroke being brushed (see _wand_press)
        self.last_wand = None       # the last wand shape made or changed (an Annotation; the app keeps it up to date)
        self._cut_alt = False       # Alt held over the viewer with the wand or a drawing tool: it would cut
        self._edge_hover = None     # freehand tool over a shape's outline: (layer index, Annotation) it would reshape
        self._dbl = None            # where a double-click that will zoom went down (it may still become a drag)
        self._press_added = None    # what the last left press did to the shape being drawn: new / corner
        self._tap = None            # a Cell point or Polygon press, shown at once and final on release (_tap_start)
        self._ghost = None          # the dot that press will place: (slide x, y, color)
        self._tool = "pan"
        self._init_rulers()
        self._tool_cursor = QCursor(Qt.OpenHandCursor)
        self._mm_hover = False
        self.animate = True              # smooth zoom for buttons and presets (the wheel stays instant)
        self._view_anim = QVariantAnimation(self)
        self._view_anim.setDuration(220)
        self._view_anim.setEasingCurve(QEasingCurve.OutCubic)
        self._view_anim.setStartValue(0.0)
        self._view_anim.setEndValue(1.0)
        self._view_anim.valueChanged.connect(self._animate_step)
        self._anim_from = self._anim_to = None
        self._wheel_target = None
        self._wheel_anchor = QPointF()
        self._wheel_under = QPointF()
        self._wheel_timer = QTimer(self, interval=16, timeout=self._wheel_step)
        self._wheel_set = None          # the slide point under the pointer after the glide's last frame
        self._wheel_from = 1.0          # the zoom a glide started from (for the session log)
        self._wheel_timer.setTimerType(Qt.PreciseTimer)
        self._zoom_rect = None
        self.rubberBandChanged.connect(self._on_rubber_band)
        self._tuning_wanted = False
        self.gpu = None                 # the GPU slide layer under the viewport (None: CPU drawing)
        self.gpu_error = None
        self.link = None                # registered slides side by side (linked.LinkGroup), or None: one slide
        self._pane_widgets = {}         # pane index -> link_panes.PaneOverlay (the panes other than this one)
        self._pane_t = {}               # pane index -> its last good transform (slide px -> widget px)
        self.tile_item.extra_requests = self._pane_requests
        if gpu_mod.enabled():
            self._start_gpu()
        self.set_layer("tissue", False)
        self.unload()

    # ----- GPU drawing ------------------------------------------------
    def _start_gpu(self):
        """Put the GPU slide layer under the viewport and make the viewport see-through. Until the
        layer has drawn its first frame the tiles are still drawn here (on the CPU), so nothing is
        ever blank; if it fails, they stay that way."""
        layer = gpu_mod.GpuSlideLayer(self)
        layer.setGeometry(self.viewport().geometry())
        layer.lower()                                  # under the viewport (and the toolbars)
        layer.ready.connect(self._gpu_ready)
        layer.failed.connect(self._gpu_failed)
        wsi.TILES.updated.connect(layer.update)
        self.viewport().setAutoFillBackground(False)
        self.gpu = layer
        layer.anno_fill, layer.cell_fill = self.annotations.fill, self.cell_fill
        self.tile_item.gpu = layer
        layer.show()

    def _gpu_ready(self):
        self.viewport().update()                       # stop drawing tiles here; the layer shows through

    def _gpu_failed(self, message):
        """The GPU path doesn't work on this computer: keep drawing on the CPU."""
        self.gpu_error = message
        layer, self.gpu = self.gpu, None
        self.tile_item.gpu = None
        if layer is not None:
            layer.hide()
        self.viewport().setAutoFillBackground(True)
        self.viewport().update()

    def gpu_active(self):
        return self.gpu is not None and self.gpu.ok is True

    def frames_drawn(self):
        """Frames drawn so far (for the frame-rate readout): the GPU layer's frames when it draws the
        slide, else the viewer's own paints."""
        return self.gpu._frame if self.gpu_active() else getattr(self, "paints", 0)

    # ----- cells ----------------------------------------------------------
    CELL_RADIUS_UM = 4.0            # a cell's dot on the slide (kept between 1.5 and 6.75 screen px) ...
    CELL_MIN_DIAMETER_UM = 2.25     # ... but zoomed far in, never less than 2.25 µm across: it grows with the tissue

    def set_cell_set(self, cells):
        """Show a slide's cells (a cells.CellSet), or none. The GPU layer draws them; edits to the set
        (cells.CellSet.edit, undo) show at once."""
        self.finish_cell_brush()
        old = self.cells
        if old is not None and self._cells_edited in old.listeners:
            old.listeners.remove(self._cells_edited)
        self.cells = cells
        self.cell_selection = np.zeros(0, np.int64)
        if cells is not None:
            cells.listeners.append(self._cells_edited)
        if self.gpu is not None:
            self.gpu.cell_radius_um = self.CELL_RADIUS_UM
            self.gpu.cell_min_diameter_um = self.CELL_MIN_DIAMETER_UM
            self.gpu.cells_visible = self.cells_shown
            self.gpu.cell_threshold = self.cell_threshold
            if cells is not None:
                self.gpu.cell_colors = self._cell_colors(cells)
            if not cells:
                self.gpu.set_cell_rows(None)
                self.gpu.set_cell_picture(None)
            else:
                self.gpu.set_cell_rows(cells.instances())
                self._send_picture()
            self.gpu.set_cell_selection(None)
        self.detections.update()

    def set_result(self, result):
        """Show an analysis result over the slide: {"image": (h, w, 4) uint8 premultiplied RGBA, "px": slide
        px per picture px} (an area or PCA run), or {"points": (x, y), "color": "#rrggbb"} (a nucleus run), or
        None. The selected objects' outline goes."""
        self.result = result
        img = None if result is None else result.get("image")
        pts = None if result is None else result.get("points")
        origin = (result or {}).get("origin", (0, 0))
        self.results.outline = []
        if img is None:
            self.results.image = None
        else:
            img = np.ascontiguousarray(img)
            self.results.image = QImage(img.data, img.shape[1], img.shape[0], img.shape[1] * 4,
                                        QImage.Format_RGBA8888_Premultiplied).copy()
            self.results.target = QRectF(*origin, img.shape[1] * result["px"], img.shape[0] * result["px"])
        col = QColor((result or {}).get("color") or "#4fc3c8")
        self.results.points = None if pts is None else (np.asarray(pts[0], np.float32), np.asarray(pts[1], np.float32))
        self.results.color = col
        self.results.point_classes = (result or {}).get("point_classes")
        colors = [QColor(c) for c in (result or {}).get("point_colors", [])]
        self.results.point_colors = colors
        if self.gpu is not None:
            self.gpu.result_visible = self.result_shown
            self.gpu.result_opacity = self.result_opacity
            self.gpu.set_result(img, 1.0 if img is None else result["px"], origin)
            rows = None
            if pts is not None and len(pts[0]):
                rows = np.empty((len(pts[0]), 4), np.float32)
                groups = self.results.point_classes
                rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3] = pts[0], pts[1], 0 if groups is None else groups, 1
            self.gpu.set_result_points(rows, (col.redF(), col.greenF(), col.blueF(), 1.0),
                                       [c.getRgbF() for c in colors])
        self.results.update()

    def set_object_outline(self, geoms):
        """The dashed outline of the objects selected in the Review tab (shapely geometries, slide px)."""
        self.results.outline = [geom_path(g) for g in geoms if g is not None and not g.is_empty]
        self.results.update()

    def set_region_outline(self, geoms):
        """Outline a measured region (a double-clicked Quantify row) until Esc or another slide is shown."""
        self.results.region = [geom_path(g) for g in geoms if g is not None and not g.is_empty]
        self.results.update()

    def set_fill(self, name, on):
        """Shading inside the objects (the left toolbar's right-click): 'annotations' (the shapes' fill; else
        outlines only) or 'detections' (cells as filled discs; else rings)."""
        on = bool(on)
        if name == "annotations":
            self.annotations.fill = on
            self.annotations.update()
            if self.gpu is not None:
                self.gpu.anno_fill = on
        else:
            self.cell_fill = on
            self.detections.update()
            if self.gpu is not None:
                self.gpu.cell_fill = on
        if self.gpu is not None:
            self.gpu.update()

    def set_result_opacity(self, value):
        self.result_opacity = float(value)
        if self.gpu is not None:
            self.gpu.result_opacity = self.result_opacity
            self.gpu.update()
        self.results.update()

    @staticmethod
    def _cell_colors(cells):
        from .cells import UNASSIGNED, UNASSIGNED_COLOR

        """The dot shader's color table: one per class, see-through for hidden or removed classes."""
        out = []
        for _n, c, shown, removed, _run in cells.classes:
            q = QColor(c)
            out.append((q.redF(), q.greenF(), q.blueF(), 1.0 if shown and not removed else 0.0))
        out.extend([(0.0, 0.0, 0.0, 0.0)] * (UNASSIGNED - len(out)))
        out.append(QColor(UNASSIGNED_COLOR).getRgbF())
        return out

    def _send_picture(self):
        cs = self.cells
        if self.gpu is not None and cs is not None:
            self.gpu.set_cell_picture(cs.count_levels(self.cell_threshold))

    def _cells_edited(self, cells, idx):
        if cells is not self.cells:
            return
        if isinstance(idx, str):                       # cells added at (or taken off) the end of the table
            if self.gpu is not None:
                n_gpu = len(self.gpu._cells) if self.gpu._cells is not None else 0
                self.gpu.set_cell_rows(cells.instances(), same_up_to=min(n_gpu, len(cells)))
                self._send_picture()
            if len(self.cell_selection) and self.cell_selection.max() >= len(cells):
                self.set_cell_selection(self.cell_selection[self.cell_selection < len(cells)])
            self.detections.update()
            return
        if idx is None:                                # the class or run list changed: colors, what's hidden
            if self.gpu is not None:
                self.gpu.cell_colors = self._cell_colors(cells)
                if len(cells):
                    self.gpu.set_cell_rows(cells.instances())
                self._send_picture()
                self.gpu.update()
            if len(self.cell_selection):
                keep = cells.shown(self.cell_selection, self.cell_threshold)
                if not keep.all():
                    self.set_cell_selection(self.cell_selection[keep])
            self.detections.update()
            return
        if self.gpu is not None and len(idx):
            self.gpu.update_cell_rows(int(idx.min()), int(idx.max()) + 1)
            self._send_picture()
        if len(self.cell_selection):                 # deleted cells leave the selection
            keep = cells.shown(self.cell_selection, self.cell_threshold)
            if not keep.all():
                self.set_cell_selection(self.cell_selection[keep])
        self.detections.update()

    def set_cell_selection(self, rows):
        """Select cells (rows of the cell set): drawn with a white rim."""
        self.cell_selection = np.unique(np.asarray(rows, np.int64)) if rows is not None else np.zeros(0, np.int64)
        if self.gpu is not None:
            sel = self.cells.instances()[self.cell_selection] if (self.cells is not None and len(self.cell_selection)) else None
            self.gpu.set_cell_selection(sel)
        self.detections.update()

    def cell_dots_visible(self):
        """Whether cells show as dots now (not hidden, not zoomed out to the picture)."""
        if self.cells is None or not self.cells_shown or not len(self.cells):
            return False
        dev = self.transform().m11() * self.devicePixelRatioF()
        lo = gpu_mod.GpuSlideLayer.DOTS_FROM
        return self.CELL_RADIUS_UM / (self.cells.mpp or 0.25) * dev >= lo

    POINT_PX = 3                 # ... and a Cell point click selects only on the dot itself (at least this far)

    def cell_point_radius(self):
        """How far from a cell's center a Cell point click still means that cell (slide px): its dot as drawn.
        Just beside it, the click places a new one."""
        m = max(1e-9, self.transform().m11())
        dev = m * self.devicePixelRatioF()
        mpp = (self.cells.mpp if self.cells else None) or 0.25
        return max(gpu_mod.dot_radius_px(self.CELL_RADIUS_UM, self.CELL_MIN_DIAMETER_UM, mpp, dev) / dev, self.POINT_PX / m)

    def cell_pick_radius(self):
        """How far from a cell's center a click still picks it (slide px): its dot, at least PICK_PX."""
        m = max(1e-9, self.transform().m11())
        dev = m * self.devicePixelRatioF()
        mpp = (self.cells.mpp if self.cells else None) or 0.25
        r_dev = gpu_mod.dot_radius_px(self.CELL_RADIUS_UM, self.CELL_MIN_DIAMETER_UM, mpp, dev)
        return max(r_dev / dev, self.PICK_PX / m)

    def unload(self):
        """Close the current slide and show the empty state."""
        self.wand_wait()                   # a wand shape being worked out lands on its own slide
        if self.link is not None:
            self.set_link(None)
        self.slide = None
        self.tile_item.set_slide(None)
        self.set_cell_set(None)
        self.set_result(None)
        self.annotations.set_doc(None)
        self._sketch = None
        self._wand = None
        self._wand_queue = []
        self.last_wand = None
        self.tuning_visible = False
        self.resetTransform()
        self.viewport().update()
        if getattr(self, "gpu", None) is not None:
            self.gpu.update()

    # ----- registered slides side by side (linked.py) -------------------
    def set_link(self, group):
        """Show `group`'s slides as panes, this viewer's own slide in the active one (group.active); None: one slide.
        Call before load(): the view's size depends on it."""
        from .link_panes import PaneOverlay
        for w in self._pane_widgets.values():
            w.hide()
            w.deleteLater()
        self._pane_widgets = {}
        self._pane_t = {}
        self.link = group
        if group is None:
            self.setViewportMargins(0, 0, 0, 0)
            if self.gpu is not None:
                self.gpu.setGeometry(self.viewport().geometry())
                self.gpu.update()
            self.overviewChanged.emit()
            return
        for k in range(len(group.slides)):
            if k != group.active:
                w = PaneOverlay(self, k)
                self._pane_widgets[k] = w
        self._layout_panes()
        for w in self._pane_widgets.values():
            w.show()
        self.overviewChanged.emit()

    def pane_rects(self):
        """The panes' rectangles (QRect, viewer px); one (the whole viewer) without registered slides."""
        if self.link is None:
            return [self.viewport().geometry()]
        return linked.pane_rects(len(self.link.slides), self.width(), self.height())

    def _layout_panes(self):
        rects = self.pane_rects()
        a = rects[self.link.active]
        W, H = self.width(), self.height()
        self.setViewportMargins(a.x(), a.y(), W - a.x() - a.width(), H - a.y() - a.height())
        if self.gpu is not None:
            self.gpu.setGeometry(0, 0, W, H)
            self.gpu.lower()
        for k, w in self._pane_widgets.items():
            w.setGeometry(rects[k])
            w.stackUnder(self.viewport())             # over the GPU layer, under the toolbars
        self._update_panes()

    def _update_panes(self):
        """The view moved: the other panes follow (their slides on the GPU layer, their label, overview, crosshair)."""
        for w in self._pane_widgets.values():
            w.update()
        if self.gpu is not None:
            self.gpu.update()

    def pane_transform(self, k):
        """Pane k's transform: its slide's px -> viewer px. The active pane's is this view's; the others follow it
        through the alignment (linked.LinkGroup.follow). None before the first good one."""
        g = self.link
        vp = self.viewport().geometry()
        own = self.viewportTransform() * QTransform.fromTranslate(vp.x(), vp.y())
        if g is None or k == g.active:
            return own
        r = self.pane_rects()[k]
        s = self.transform().m11()
        inv, _ok = self.viewportTransform().inverted()
        centre = inv.map(QPointF(vp.width() / 2, vp.height() / 2))
        t = g.follow(g.active, k, centre, s, QRectF(r).center(), 0.25 * min(vp.width(), vp.height()) / max(s, 1e-12))
        if t is not None:
            self._pane_t[k] = t
        return self._pane_t.get(k)

    def gpu_panes(self):
        """For the GPU layer: [{slide, t (slide px -> layer px), rect (QRectF, layer px), active}]."""
        g = self.link
        off = self.gpu.pos() if self.gpu is not None else QPoint()
        to_layer = QTransform.fromTranslate(-off.x(), -off.y())
        if g is None:
            vp = self.viewport().geometry()
            return [{"slide": self.slide, "t": self.pane_transform(0) * to_layer,
                     "rect": QRectF(vp).translated(-off.x(), -off.y()), "active": True}]
        out = []
        for k, r in enumerate(self.pane_rects()):
            t = self.pane_transform(k)
            if t is None:
                continue
            out.append({"slide": g.slides[k], "t": t * to_layer, "rect": QRectF(r).translated(-off.x(), -off.y()),
                        "active": k == g.active})
        return out

    def _pane_requests(self):
        """The other panes' tiles to load (see TiledSlideItem.paint): around the view, coarse cover first."""
        g = self.link
        if g is None or self.gpu is None:
            return []
        dpr = self.devicePixelRatioF()
        icc_on = self.tile_item.icc
        out = []
        for k, r in enumerate(self.pane_rects()):
            if k == g.active:
                continue
            t = self.pane_transform(k)
            s = g.slides[k]
            if t is None or not getattr(s, "is_real", False) or s.error:
                continue
            vis = linked.visible(t * QTransform.fromTranslate(-r.x(), -r.y()), r.width(), r.height(), s.width, s.height)
            if vis.isEmpty():
                continue
            icc = icc_on and s.has_icc()
            level = s.level_for(1.0 / max(1e-9, linked.scale_of(t) * dpr))
            top = s.level_count - 1
            ds = s.downsamples[level]
            span = wsi.TILE * ds
            cover = min(top, level + 2)
            if cover > level:
                c0, c1, r0, r1 = TiledSlideItem._tile_range(s.downsamples[cover], vis, s.level_dims[cover])
                out += [(s, wsi.COVER, cover, c, rr, icc) for rr in range(r0, r1 + 1) for c in range(c0, c1 + 1)]
            c0, c1, r0, r1 = TiledSlideItem._tile_range(ds, vis, s.level_dims[level])
            mid = vis.center()
            cells = sorted(((c, rr) for rr in range(r0, r1 + 1) for c in range(c0, c1 + 1)),
                           key=lambda q: ((q[0] + .5) * span - mid.x()) ** 2 + ((q[1] + .5) * span - mid.y()) ** 2)
            out += [(s, wsi.VISIBLE, level, c, rr, icc) for c, rr in cells]
            ring = vis.adjusted(-span, -span, span, span)
            n0, n1, m0, m1 = TiledSlideItem._tile_range(ds, ring, s.level_dims[level])
            out += [(s, wsi.NEIGHBOUR, level, c, rr, icc) for rr in range(m0, m1 + 1) for c in range(n0, n1 + 1)
                    if not (c0 <= c <= c1 and r0 <= rr <= r1)]
        return out

    def set_link_cursor(self, k, point):
        """The mouse is over pane k at slide point `point` (None: off the panes): the crosshair in the others."""
        g = self.link
        if g is None:
            return
        g.cursor = None if point is None else (k, QPointF(point))
        for j, w in self._pane_widgets.items():
            if j != k or point is None:
                w.update()
        self.viewport().update()

    def leaveEvent(self, e):
        super().leaveEvent(e)
        self._space_at = None                       # back over the slide elsewhere: no jump
        if self.link is not None and self.link.cursor is not None and self.link.cursor[0] == self.link.active:
            self.set_link_cursor(self.link.active, None)

    def _draw_link_marks(self, painter, vw, vh):
        """Registered slides: the crosshair from another pane's mouse, and a thin accent line along the top
        (this is the pane the tools work in)."""
        g = self.link
        pen = QPen(QColor(theme.ACCENT_BRIGHT), 2)
        painter.setPen(pen)
        painter.drawLine(QPointF(0, 1), QPointF(vw, 1))
        if g.cursor is not None and g.cursor[0] != g.active:
            p = g.map_point(g.cursor[0], g.active, g.cursor[1])
            draw_crosshair(painter, self.mapFromScene(p))

    def right_overview_rect(self):
        """The overview in the top-right pane (viewer px), for placing the toolbars; None when hidden."""
        if self.link is None:
            return self.overview_rect()
        n = len(self.link.slides)
        k = linked.grid(n)[0] - 1
        if k == self.link.active:
            r = self.overview_rect()
            return r.translated(self.viewport().geometry().topLeft()) if r is not None else None
        w = self._pane_widgets.get(k)
        r = w.overview_rect() if w is not None else None
        return r.translated(w.pos()) if r is not None else None

    def overview_size(self, slide):
        """(width, height) of a slide's overview at the overview's width."""
        reg = QRectF(*slide.content_rect())
        aspect = reg.height() / reg.width()
        tw = self.minimap_w
        th = tw * aspect
        if th > tw * OVERVIEW_MAX_ASPECT:          # tall slides: cap the height, narrow the overview instead
            th = tw * OVERVIEW_MAX_ASPECT
            tw = th / aspect
        return tw, th

    # ----- public API -------------------------------------------------
    def load(self, slide):
        """Show a slide (a RealSlide, read from its file)."""
        self.wand_wait()                   # a wand shape being worked out lands on its own slide
        slide.open()
        if slide.error:
            raise RuntimeError(slide.error)
        slide.thumb_pixmap(self.tile_item.icc)
        wsi.THUMBS.request(slide, prewarm=True)   # background: decode slow coarse levels ahead (OME-TIFF)
        wsi.TILES.pin_levels(slide, self.tile_item.icc and slide.has_icc())   # coarse levels stay in memory
        self.tile_item.set_slide(slide)
        self.set_cell_set(None)            # the main window gives the slide's cells, if it has any
        self.slide = slide
        w, h = slide.width, slide.height
        pad = max(w, h) * 0.1          # pan a little past the edges, no further
        self.scene().setSceneRect(QRectF(-pad, -pad, w + 2 * pad, h + 2 * pad))
        self.detections.set_rect(QRectF(0, 0, w, h))
        self.annotations.set_rect(QRectF(0, 0, w, h))
        self.results.set_rect(QRectF(0, 0, w, h))
        self.set_result(None)              # the main window gives the slide's result, if it has one
        self.results.region = []
        self._sketch = None
        self._wand = None
        self._wand_queue = []
        self._mm_cache = None
        # zoom limits: from 0.2x (or the whole slide fitted, if that is less) up to 500x
        self.min_scale = min(MIN_MAG / slide.base_mag, self._fit_scale(self._content()))
        self.max_scale = MAX_MAG / slide.base_mag
        self.tuning_visible = self._tuning_wanted
        lock, self.zoom_lock = self.zoom_lock, None     # a new slide starts fitted (the Live Preview snaps it again)
        self.fit()
        self.zoom_lock = lock
        self._clamp_lp()
        self._emit_tuning()

    def view_state(self):
        """Current zoom and center, so a tab can return to where it was."""
        return self.transform(), self.mapToScene(self.viewport().rect().center())

    def restore_view(self, state):
        transform, centre = state
        self.setTransform(transform)
        self.centerOn(centre)
        self._zoom_changed()

    def _fit_scale(self, rect):
        vp = self.viewport().rect()
        return min(vp.width() / rect.width(), vp.height() / rect.height())

    def _content(self):
        """The scanned part of the slide, with a small margin."""
        x, y, w, h = self.slide.content_rect() if self.slide else (0, 0, SLIDE_W, SLIDE_H)
        m = max(w, h) * 0.02
        return QRectF(x, y, w, h).adjusted(-m, -m, m, m)

    def fit(self, animated=False):
        if self._zoom_refused():
            return
        rect = self._content()
        self.animate_to(self._fit_scale(rect), rect.center(), animated)

    def set_icc(self, on):
        """Show slides color-corrected with their ICC profile (when they have one), or as stored."""
        self.tile_item.icc = on
        self.tile_item.invalidate()
        if self.slide is not None and self.slide.is_real:
            wsi.TILES.pin_levels(self.slide, on and self.slide.has_icc())
        self._mm_cache = None
        self.tile_item.update()
        self.viewport().update()
        if self.gpu is not None:
            self.gpu.update()

    def set_levels(self, levels):
        """Display levels (display.Levels) to show the slide through, or None for the slide as stored.
        Display only: tiles, analysis and exports keep the original pixels."""
        if levels is not None and levels.is_identity():
            levels = None
        old = self.tile_item.levels
        if (old is None) == (levels is None) and (old is None or old == levels):
            return
        self.tile_item.levels = levels.copy() if levels is not None else None
        self.tile_item._lv_cache.clear()
        self.tile_item.invalidate()
        self._mm_cache = None
        self.viewport().update()
        if self.gpu is not None:
            self.gpu.update()

    def magnification(self):
        """Current magnification, relative to the slide's scan objective (e.g. 20x or 40x)."""
        return self.transform().m11() * (self.slide.base_mag if self.slide else BASE_MAG)

    def um_per_px(self):
        """Microns per level-0 pixel, or None when the file doesn't record it."""
        return self.slide.mpp if self.slide else None

    def animate_to(self, scale, centre=None, animated=True):
        """Move to a zoom level and center, smoothly unless animation is off."""
        scale = min(self.max_scale, max(self.min_scale, scale))
        if self.zoom_lock is not None:              # locked: only the center may move
            scale = self.zoom_lock
        if centre is None:
            centre = self.mapToScene(self.viewport().rect().center())
        self._view_anim.stop()
        if not (animated and self.animate and self.isVisible()):
            self._set_view(scale, QPointF(centre))
            return
        self._anim_from = (self.transform().m11(), self.mapToScene(self.viewport().rect().center()))
        self._anim_to = (scale, QPointF(centre))
        self._view_anim.start()

    def _animate_step(self, t):
        if not self._anim_from:
            return
        (s0, c0), (s1, c1) = self._anim_from, self._anim_to
        s = s0 * (s1 / s0) ** t                          # even zoom speed on a log scale
        self._set_view(s, QPointF(c0.x() + (c1.x() - c0.x()) * t, c0.y() + (c1.y() - c0.y()) * t))

    def _set_view(self, scale, centre):
        self.setTransform(QTransform.fromScale(scale, scale))
        self.centerOn(centre)
        self._zoom_changed()

    def zoom_step(self, factor):
        """Zoom in or out around the view center (toolbar buttons)."""
        if self._zoom_refused():
            return
        self.animate_to(self.transform().m11() * factor)

    MIN_SCALE, MAX_SCALE = 0.05, MAX_MAG / BASE_MAG   # defaults (no slide open)

    def zoom_by(self, factor, at=None):
        """Zoom by `factor` at once, keeping the slide point under viewport point `at` (the wheel's pointer)
        where it is (the view's center without one). Worked out here, not by Qt's "under the mouse" anchor:
        that uses the last mouse move Qt itself saw, which a pan by the Select tool leaves behind (the view
        jumped back by the pan on the next touchpad zoom)."""
        if self._zoom_refused():
            return
        self._view_anim.stop()
        cur = self.transform().m11()
        target = min(self.max_scale, max(self.min_scale, cur * factor))
        if abs(target - cur) > 1e-9:
            vc = QPointF(self.viewport().width() / 2, self.viewport().height() / 2)
            a = QPointF(at) if at is not None else vc
            under = self._to_scene(a)
            self._set_view(target, QPointF(under.x() - (a.x() - vc.x()) / target,
                                           under.y() - (a.y() - vc.y()) / target))
            now = time.monotonic()
            if now - getattr(self, "_zoom_logged", 0.0) > 0.5:        # touchpad steps come many a second
                self._zoom_logged = now
                sessionlog.log("zoom", f"step: {cur:.3g} -> {target:.3g} screen px per slide px, tool {self._tool}")

    def zoom_to_mag(self, mag):
        if self._zoom_refused():
            return
        self.animate_to(mag / (self.slide.base_mag if self.slide else BASE_MAG))

    def zoom_to_rect(self, rect):
        """Fit a scene rectangle into the view (zoom to region)."""
        if self._zoom_refused():
            return
        self.animate_to(self._fit_scale(rect), rect.center())

    def set_layer(self, name, visible):
        if name == "tissue":                  # analysis results (the PCA feature map)
            self._tissue_shown = self.result_shown = visible
            if self.gpu is not None:
                self.gpu.result_visible = visible
                self.gpu.update()
            self.results.update()
        elif name == "detections":
            self.cells_shown = visible
            self.detections.setVisible(visible)
            if self.gpu is not None:
                self.gpu.cells_visible = visible
                self.gpu.update()
        elif name == "annotations":
            self.annotations.setVisible(visible)
            if self.gpu is not None:
                self.gpu.annotations_visible = visible
                self.gpu.update()
            if self.link is not None:
                self._update_panes()
        elif name == "tuning":
            self._tuning_wanted = visible
            self.tuning_visible = visible and self.slide is not None
            if self.tuning_visible:
                self.place_tuning()       # always reappears in the center of the viewer
                self._emit_tuning()
            self.viewport().update()
        elif name == "label":
            self.show_label = visible
            self.viewport().update()
            self.overviewChanged.emit()

    # ----- Live Preview box: fixed in the viewer, moved only by dragging its tab --------
    def tuning_screen_rect(self):
        """The box in viewport pixels (without its tab)."""
        return QRectF(self.lp_pos, QSizeF(self.tune_px, self.tune_px))

    def tuning_scene_rect(self):
        """The part of the slide under the box, in scene (slide pixel) coordinates."""
        return self.mapToScene(self.tuning_screen_rect().toRect()).boundingRect()

    def _lp_tab_rect(self):
        r = self.tuning_screen_rect()
        return QRectF(r.left(), r.top() - TUNE_TAG_H, TUNE_TAG_W, TUNE_TAG_H)

    def _tuning_close_rect(self):
        if not (self.slide and self.tuning_visible):
            return None
        t = self._lp_tab_rect()
        return QRectF(t.right() - 28, t.top(), 28, t.height())

    def set_tuning_size(self, px):
        """The box's side in screen px (kept inside the viewer, centered on where it was)."""
        px = int(min(px, max(TUNE_PX, min(self.viewport().width(), self.viewport().height() - TUNE_TAG_H) -
                               2 * MARGIN)))
        if px == self.tune_px:
            return
        c = self.tuning_screen_rect().center()
        self.tune_px = px
        self.lp_pos = QPointF(c.x() - px / 2, c.y() - px / 2)
        self._clamp_lp()
        self.viewport().update()
        if self.tuning_visible:
            self._tune_timer.start()

    def set_tuning_preview(self, image, rect, note=""):
        """An AI model's preview in the box: `image` (QImage) covering `rect` (scene px), or None; `note`: a line
        shown in the box."""
        self.lp_image, self.lp_rect, self.lp_note = image, (QRectF(rect) if rect is not None else None), note
        self.viewport().update()

    def snap_tuning(self, scale):
        """Zoom to `scale` (screen px per slide px) keeping the slide under the box's center where it is, and hold
        the zoom there (zooming is refused until unlock_zoom; panning still works)."""
        r = self.tuning_screen_rect()
        p = self.mapToScene(r.center().toPoint())
        vc = QPointF(self.viewport().rect().center())
        d = vc - r.center()
        s = min(self.max_scale, max(self.min_scale, scale))
        self.zoom_lock = None
        self.animate_to(s, QPointF(p.x() + d.x() / s, p.y() + d.y() / s), animated=False)
        self.zoom_lock = s
        self.zoomLockChanged.emit(True)

    def unlock_zoom(self):
        if self.zoom_lock is not None:
            self.zoom_lock = None
            self.zoomLockChanged.emit(False)

    def _zoom_refused(self):
        """While the zoom is locked: say so (once per gesture is enough; the main window shows a message)."""
        if self.zoom_lock is None:
            return False
        self.zoomRefused.emit()
        return True

    def _clamp_lp(self):
        """Keep the box and its tab inside the viewer (only matters when the viewer shrinks)."""
        vw, vh = self.viewport().width(), self.viewport().height()
        x = min(max(self.lp_pos.x(), MARGIN), max(MARGIN, vw - self.tune_px - MARGIN))
        y = min(max(self.lp_pos.y(), MARGIN + TUNE_TAG_H), max(MARGIN + TUNE_TAG_H, vh - self.tune_px - MARGIN))
        self.lp_pos = QPointF(x, y)

    def place_tuning(self):
        """Center the box (tab included) in the viewer."""
        vw, vh = self.viewport().width(), self.viewport().height()
        self.lp_pos = QPointF((vw - self.tune_px) / 2, (vh - self.tune_px + TUNE_TAG_H) / 2)
        self._clamp_lp()
        self.viewport().update()

    def scrollContentsBy(self, dx, dy):
        super().scrollContentsBy(dx, dy)
        if getattr(self, "link", None) is not None:
            self._update_panes()
        if hasattr(self, "tile_item"):
            self.tile_item.note_motion()
        if getattr(self, "tuning_visible", False):
            self._tune_timer.start()      # new tissue under the box: the preview redraws once panning settles

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if getattr(self, "link", None) is not None:
            self._layout_panes()
        elif getattr(self, "gpu", None) is not None:
            self.gpu.setGeometry(self.viewport().geometry())
        if hasattr(self, "lp_pos"):
            self._clamp_lp()

    # ----- slide label (resizable sticker) --------------------------------
    def label_rect(self):
        if not (self.show_label and self.slide):
            return None
        return QRectF(MARGIN, MARGIN, self.label_size, self.label_size)

    def _label_grip(self):
        r = self.label_rect()
        return QRectF(r.right() - 20, r.bottom() - 20, 20, 20) if r else None

    def set_det_threshold(self, v):
        """Hide cells whose probability is below v (0..1)."""
        self.cell_threshold = float(v)
        if self.gpu is not None:
            self.gpu.cell_threshold = self.cell_threshold
            self._send_picture()
        self.detections.update()
        self._emit_tuning()

    def _move_cell_brush(self, pos):
        point = self._to_scene(pos)
        last = self._brush_pos
        self._brush_pos = point
        radius = tool_px(self.tool_sizes["brush"]) / (2 * linked.scale_of(self.viewportTransform()))
        self.cellBrushMoved.emit(last.x(), last.y(), point.x(), point.y(), radius)

    def finish_cell_brush(self):
        if self._brush_pos is not None:
            self._brush_pos = None
            self.cellBrushFinished.emit()

    def set_tool(self, tool):
        self._tap_cancel()
        self.finish_cell_brush()
        if self._sketch is not None:
            self.cancel_sketch()
        self._lasso = None
        self._wand = None
        self._cut_alt = False
        self._edge_hover = None
        self._ruler = self._ruler_hover = None
        if tool not in ("select", "lasso", "ruler"):
            self._ruler_sel = []
        if tool != getattr(self, "_tool", None):
            sessionlog.log("tool", tool)
        self._tool = tool
        if tool == "wand":
            _wand_warm_up()
        if tool == "pan":
            self.setDragMode(QGraphicsView.ScrollHandDrag)
        elif tool == "zoombox":                     # drawn here (white dashed), not Qt's rubber band
            self.setDragMode(QGraphicsView.NoDrag)
        else:
            self.setDragMode(QGraphicsView.NoDrag)
        self._update_tool_cursor()

    def _update_tool_cursor(self):
        t = self._tool
        if t == "pan":
            self._tool_cursor = QCursor(Qt.OpenHandCursor)
        elif t == "zoombox":
            self._tool_cursor = zoom_cursor()
        elif t == "select":
            self._tool_cursor = QCursor(Qt.ArrowCursor)
        elif t == "wand" and self._wand_waiting():  # a stroke waiting for the view, or queued behind another
            self._tool_cursor = QCursor(Qt.BusyCursor)
        elif t in self.tool_sizes:          # brush and wand: a circle of fixed screen size
            self._tool_cursor = circle_cursor(tool_px(self.tool_sizes[t]), dashed=t == "wand",
                                              minus=t == "wand" and self._cut_alt, badge=t)
        else:
            self._tool_cursor = crosshair_cursor(minus=t in DRAW_TOOLS and self._cut_alt)
        self._wand_busy_on = t == "wand" and self._wand_waiting()
        self.viewport().setCursor(self._tool_cursor)

    def set_tool_size(self, tool, size):
        self.tool_sizes[tool] = size
        if self._tool == tool:
            self._update_tool_cursor()

    def set_overview_visible(self, on):
        self.show_minimap = on
        self.viewport().update()
        self.overviewChanged.emit()

    # ----- overview (minimap) geometry, in viewport pixels ------------
    def overview_rect(self):
        """The overview image's rectangle, or None when hidden."""
        if not (self.show_minimap and self.slide):
            return None
        tw, th = self.overview_size(self.slide)
        return QRectF(self.viewport().width() - tw - MARGIN - 4, MARGIN + 4, tw, th)

    def _overview_region(self):
        """The part of the slide the overview shows: the scanned area, not the empty glass around it."""
        return QRectF(*self.slide.content_rect())

    def _overview_frame(self):
        r = self.overview_rect()
        p = OVERVIEW_PAD
        return r.adjusted(-p, -p, p, p) if r else None

    def _overview_grip(self):
        f = self._overview_frame()
        return QRectF(f.left(), f.bottom() - 20, 20, 20) if f else None

    def _overview_to_scene(self, pos):
        r, reg = self.overview_rect(), self._overview_region()
        return QPointF(reg.x() + min(max((pos.x() - r.x()) / r.width(), 0), 1) * reg.width(),
                       reg.y() + min(max((pos.y() - r.y()) / r.height(), 0), 1) * reg.height())

    def _overview_pixmap(self):
        r = self.overview_rect()
        icc = self.tile_item.icc and self.slide.has_icc()
        lv = self.tile_item.levels
        key = (id(self.slide), int(r.width()), icc, lv.key() if lv is not None else None)
        if not self._mm_cache or self._mm_cache[:4] != key:
            dpr = self.devicePixelRatioF()
            thumb, reg = self.tile_item.thumb(icc), self._overview_region()
            kx, ky = thumb.width() / self.slide.width, thumb.height() / self.slide.height
            crop = thumb.copy(QRectF(reg.x() * kx, reg.y() * ky, reg.width() * kx, reg.height() * ky).toRect())
            pm = crop.scaled(int(r.width() * dpr), int(r.height() * dpr), Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
            pm.setDevicePixelRatio(dpr)
            self._mm_cache = (*key, pm)
        return self._mm_cache[-1]

    def _navigate_overview(self, pos):
        self.centerOn(self._overview_to_scene(pos))
        self.viewport().update()

    def _on_rubber_band(self, view_rect, from_scene, to_scene):
        if not view_rect.isNull():
            self._zoom_rect = (QRectF(from_scene, to_scene).normalized(), view_rect)
        elif self._zoom_rect:
            rect, vr = self._zoom_rect
            self._zoom_rect = None
            if vr.width() > 8 and vr.height() > 8:   # ignore plain clicks
                self.zoom_to_rect(rect)

    # ----- internals --------------------------------------------------
    def _emit_tuning(self):
        if not self.slide:
            return
        r = self.tuning_scene_rect()       # the box shows a model's output only; it counts nothing
        self.tuningChanged.emit({"rect": (r.left(), r.top(), r.width(), r.height())})

    def _zoom_changed(self):
        self.tile_item.note_motion()
        if self.link is not None:
            self._update_panes()
        self.zoomChanged.emit(self.magnification())
        if self.tuning_visible:
            self._tune_timer.start()
        self.viewport().update()

    WHEEL_STEP = 1.2               # zoom per mouse-wheel notch
    WHEEL_EASE = 0.3               # share of the remaining zoom done per frame (about 150 ms per notch)

    def wheelEvent(self, e):
        """Mouse wheel: each notch glides to the next zoom over a few frames, keeping the point
        under the pointer still. Touchpads send many small steps and zoom immediately."""
        if not self.slide:
            return
        if self._wand is not None:                       # in the middle of a wand stroke: how choosy it is
            self._wand_wheel(e)
            return
        dy = e.angleDelta().y()
        if not dy:
            return
        if self._zoom_refused():
            return
        factor = self.WHEEL_STEP ** (dy / 120)
        if not (self.animate and e.pixelDelta().isNull() and abs(dy) >= 120):
            self._wheel_target = None
            self.zoom_by(factor, e.position())
            return
        if not self._wheel_timer.isActive():
            self._wheel_from, self._wheel_set = self.transform().m11(), None
        base = self._wheel_target or self.transform().m11()
        self._wheel_target = min(self.max_scale, max(self.min_scale, base * factor))
        if not self._wheel_timer.isActive() or (e.position() - self._wheel_anchor).manhattanLength() > 2:
            self._wheel_anchor = e.position()
            self._wheel_under = self.mapToScene(e.position().toPoint())   # fixed for the whole glide
        self._view_anim.stop()
        if not self._wheel_timer.isActive():
            self._wheel_timer.start()

    def _wheel_step(self):
        target = self._wheel_target
        if target is None:
            self._wheel_timer.stop()
            return
        cur = self.transform().m11()
        ratio = target / cur
        if abs(math.log(ratio)) < 0.004:                  # close enough: land exactly
            nxt, self._wheel_target = target, None
            self._wheel_timer.stop()
        else:
            nxt = cur * ratio ** self.WHEEL_EASE           # even steps on a log scale
        a, under = self._wheel_anchor, self._wheel_under   # the slide point under the pointer stays put
        vc = QPointF(self.viewport().width() / 2, self.viewport().height() / 2)
        now = self.mapToScene(a.toPoint())
        if self._wheel_set is not None and (abs(now.x() - self._wheel_set.x()) + abs(now.y() - self._wheel_set.y())) \
                * cur > 3:                              # moved by something else since the last frame (a pan):
            under = self._wheel_under = now             # glide around where it is now, don't snap back
        self._set_view(nxt, QPointF(under.x() - (a.x() - vc.x()) / nxt, under.y() - (a.y() - vc.y()) / nxt))
        self._wheel_set = self.mapToScene(a.toPoint())
        if self._wheel_target is None:
            self._wheel_set = None
            sessionlog.log("zoom", f"wheel: {self._wheel_from:.3g} -> {nxt:.3g} screen px per slide px, at "
                                   f"({under.x():,.0f}, {under.y():,.0f}), tool {self._tool}")

    # ----- left + right together: pan, whatever the tool ---------------------
    @staticmethod
    def _both(e):
        b = e.buttons()
        return bool(b & Qt.LeftButton) and bool(b & Qt.RightButton)

    def _chord_start(self, e):
        """The second button of a left + right press: take back what the first one started (a polygon
        corner, a shape being dragged, a zoom box, an overview drag), then pan until both are up."""
        pos = e.position()
        self._tap_cancel()
        self._drag = None
        sk = self._sketch
        if sk is not None:
            if sk["tool"] == "poly":
                if self._press_added == "new":
                    self.cancel_sketch()
                elif self._press_added == "corner" and len(sk["pts"]) > 1:
                    sk["pts"].pop()                 # a polygon in progress stays; keep drawing after the pan
            elif self._press_added == "new":
                self.cancel_sketch()
        pressed, self._cell_press = self._cell_press, None
        fresh = pressed is not None and time.monotonic() - pressed[1] < self.CHORD_S
        if fresh and pressed[0] == "brush" and self._brush_pos is not None:
            self._brush_pos = None
            self.cellBrushCancelled.emit()
        self.finish_cell_brush()
        self._press_added = None
        self._lasso = None                          # a lasso in progress is dropped
        self._wand = None                           # so is a wand stroke
        self._wand_sync_busy()
        self._zoom_rect = None                      # end Qt's own left drag (hand pan, zoom box) without zooming
        QGraphicsView.mouseReleaseEvent(self, QMouseEvent(QEvent.MouseButtonRelease, pos, e.globalPosition(),
                                                          Qt.LeftButton, Qt.RightButton, Qt.NoModifier))
        self._chord = pos
        self._chord_rest = QPointF(0, 0)
        self._chord_used = True
        self.viewport().setCursor(Qt.ClosedHandCursor)
        self.viewport().update()

    def _stop_glide(self):
        """A wheel glide re-centers every frame: it would fight a pan (the view bouncing), so the pan wins."""
        if self._wheel_timer.isActive():
            self._wheel_timer.stop()
            self._wheel_target = None

    def _pan_start(self, pos):
        """Pan by dragging, whatever the tool: the right button, or the left one with Space held."""
        self._chord = QPointF(pos)
        self._chord_rest = QPointF(0, 0)
        self.viewport().setCursor(Qt.ClosedHandCursor)

    _TRACED = frozenset((QEvent.MouseButtonPress, QEvent.MouseButtonDblClick, QEvent.MouseMove,
                         QEvent.MouseButtonRelease, QEvent.Wheel))

    def _trace(self, t, e):
        """What the mouse or touchpad sent to the slide, for the session log: a line per drag (which button, how far,
        how far the view went with it) and one per Space hold (whether any press or movement arrived)."""
        held, p = self._space_log, self._press_log
        after = self._after
        if after is not None:
            if t == QEvent.MouseMove:
                after["moves"] += 1
            elif t in (QEvent.MouseButtonPress, QEvent.MouseButtonDblClick):
                after["presses"] += 1
        if t == QEvent.Wheel:
            if held is not None:
                held["wheel"] += 1
            return
        pos = e.position()
        if t == QEvent.MouseMove:
            if held is not None:
                if held["last"] is not None:
                    held["path"] += (pos - held["last"]).manhattanLength()
                held["last"], held["moves"] = QPointF(pos), held["moves"] + 1
            if p is not None:
                if not e.buttons() & p["button"]:
                    self._trace_end(pos, "release not seen")
                else:
                    p["moves"] += 1
                    p["far"] = max(p["far"], (pos - p["pos"]).manhattanLength())
            return
        if t == QEvent.MouseButtonRelease:
            if p is not None and e.button() == p["button"]:
                p["far"] = max(p["far"], (pos - p["pos"]).manhattanLength())
                # after the viewer has handled it, so the line says where the view ended up
                QTimer.singleShot(0, lambda p=p, pos=QPointF(pos): self._trace_end(pos, "", p))
                self._press_log = None
            return
        if p is not None and not e.buttons() & p["button"]:
            self._trace_end(pos, "release not seen")
        if held is not None:
            held["presses"] += 1
        if self._press_log is None:                 # (a second button during a drag: still the first one's line)
            self._press_log = {"button": e.button(), "pos": QPointF(pos), "t": time.monotonic(), "moves": 0, "far": 0.0,
                               "space": self._space, "tool": self._tool, "second": t == QEvent.MouseButtonDblClick,
                               "view": (self.horizontalScrollBar().value(), self.verticalScrollBar().value())}

    def _trace_end(self, pos, note, p=None):
        if p is None:
            p, self._press_log = self._press_log, None
        if p["far"] < 4 and not p["space"] and not note:
            return                                  # a plain click: its press is logged already
        d = pos - p["pos"]
        vx, vy = self.horizontalScrollBar().value() - p["view"][0], self.verticalScrollBar().value() - p["view"][1]
        name = {Qt.LeftButton: "left", Qt.RightButton: "right", Qt.MiddleButton: "middle"}.get(p["button"], "other")
        sessionlog.log("drag", f"{name} button{' with Space' if p['space'] else ''}, tool {p['tool']}: pointer "
                               f"{d.x():+.0f}, {d.y():+.0f} screen px in {time.monotonic() - p['t']:.2f} s "
                               f"({p['moves']} moves), view {-vx:+d}, {-vy:+d}"
                               + (", second press of a double-click" if p["second"] else "")
                               + (f", {note}" if note else ""))

    def eventFilter(self, obj, e):
        t = e.type()
        if t in self._TRACED and self.slide is not None and obj is self.viewport():
            self._trace(t, e)
            return False
        if t in (QEvent.KeyPress, QEvent.KeyRelease) and e.key() == Qt.Key_Space:
            # Space never presses a button, anywhere in the app: it is the pan key, and one that happens to have the
            # keyboard (a slide tab's close button did) would be clicked by it.
            button = isinstance(obj, QAbstractButton)
            if e.isAutoRepeat():
                return self._space or button
            if t == QEvent.KeyRelease:
                held = self._space
                self._set_space(False)
                return held or button
            if not e.modifiers() and self._takes_space():
                self._set_space(True)
                return True
            if button:
                sessionlog.log("key", f"Space kept from the button '{obj.text() or obj.toolTip().split(chr(10))[0]}'")
                return True
        elif t == QEvent.ApplicationDeactivate:
            self._set_space(False)
        return False

    def _space_sample(self):
        """While Space is held, every quarter second: the pointer moves the slide was sent, and how far Windows'
        own pointer went ("off": not over the slide). A moving pointer with no moves is DIVA's fault; a still one
        is the finger, the touchpad or Windows."""
        s = self._space_log
        if s is None or len(s["parts"]) >= 60:          # (15 s is plenty)
            return
        now = QCursor.pos()
        went = (now - s["cursor"]).manhattanLength()
        s["parts"].append(f"{s['moves'] - s['seen']}/{went}" + ("" if self.viewport().underMouse() else "off"))
        s["seen"], s["cursor"] = s["moves"], now

    def _takes_space(self):
        """Space is the viewer's while the pointer or the keyboard is on the slide, and nobody is typing."""
        if not self.slide or not self.isVisible():
            return False
        if QApplication.activeModalWidget() is not None or QApplication.activePopupWidget() is not None:
            return False
        f = QApplication.focusWidget() or self.window().focusWidget()
        if isinstance(f, (QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox)) or \
                (isinstance(f, QComboBox) and f.isEditable()):
            return False
        return self.viewport().underMouse() or f is self or f is self.viewport()

    def _set_space(self, on):
        if on == self._space:
            return
        self._space = on
        self._space_at = None
        if self._chord is None:
            self.viewport().setCursor(Qt.ClosedHandCursor if on else self._tool_cursor)
        if on:
            self._after_end()
            self._space_log = {"t": time.monotonic(), "presses": 0, "moves": 0, "path": 0.0, "wheel": 0, "last": None,
                               "view": (self.horizontalScrollBar().value(), self.verticalScrollBar().value()),
                               "parts": [], "seen": 0, "cursor": QCursor.pos()}
            self._space_timer.start()
            return
        self._space_timer.stop()
        self._space_sample()                            # the last, shorter stretch
        s, self._space_log = self._space_log, None
        if s is not None:
            vx = s["view"][0] - self.horizontalScrollBar().value()
            vy = s["view"][1] - self.verticalScrollBar().value()
            sessionlog.log("space", f"held {time.monotonic() - s['t']:.2f} s, tool {self._tool}: {s['presses']} presses, "
                                    f"{s['moves']} pointer moves ({s['path']:.0f} screen px), {s['wheel']} wheel steps "
                                    f"reached the slide, view {vx:+d}, {vy:+d}; per 0.25 s, moves received/px the "
                                    f"Windows pointer went: {' '.join(s['parts'])}")
            self._after = {"t": time.monotonic(), "presses": 0, "moves": 0, "parts": [], "path": 0, "n": 0,
                           "cursor": QCursor.pos(), "down": False, "downs": 0}
            self._after_timer.start()

    AFTER_S = 5.0       # how long the log keeps watching once Space is let go

    def _after_sample(self):
        """Just after Space: does the pointer move, does Windows see a button, and does any of it get here? (A
        touchpad that ignores taps after a key would show as a still pointer and no button.)"""
        a = self._after
        if a is None:
            return
        at = QCursor.pos()
        a["path"] += (at - a["cursor"]).manhattanLength()
        a["cursor"] = at
        down = _windows_button_down()
        a["downs"] += down and not a["down"]
        a["down"] = down
        a["n"] += 1
        done = time.monotonic() - a["t"] >= self.AFTER_S
        if a["n"] >= 5 or done:
            over = self.viewport().rect().contains(self.viewport().mapFromGlobal(at))
            a["parts"].append(f"{a['moves']}/{a['path']}" + ("" if over else "off"))
            a["moves"] = a["path"] = a["n"] = 0
        if done:
            self._after_end()

    def _after_end(self):
        a, self._after = self._after, None
        self._after_timer.stop()
        if a is not None:
            sessionlog.log("after space", f"{time.monotonic() - a['t']:.1f} s: {a['presses']} presses reached the "
                                          f"slide, Windows saw a button go down {a['downs']} times; per 0.25 s, moves "
                                          f"received/px the Windows pointer went: {' '.join(a['parts'])}")

    def _chord_move(self, pos):
        d = pos - self._chord + self._chord_rest
        self._chord = pos
        dx, dy = round(d.x()), round(d.y())
        self._chord_rest = QPointF(d.x() - dx, d.y() - dy)
        h, v = self.horizontalScrollBar(), self.verticalScrollBar()
        h.setValue(h.value() - dx)
        v.setValue(v.value() - dy)

    def mousePressEvent(self, e):
        pos = e.position()
        self._second_press, self._cell_grab, self._dbl = False, None, None
        if self._chord is not None:
            return
        if self.slide and self._both(e):
            self._rpress = None
            self._chord_start(e)
            return
        self._tap_cancel()
        self._press_added = None
        if self.slide and e.button() == Qt.LeftButton and self._space:
            self._pan_start(pos)
            return
        if self.slide and e.button() == Qt.LeftButton:
            close = self._tuning_close_rect()
            if close and close.contains(pos):
                self.set_layer("tuning", False)
                self.tuningClosed.emit()
                return
            if self.tuning_visible and self._lp_tab_rect().contains(pos):
                self._drag = ("lp", pos - self.lp_pos)       # move the box by its tab
                self.viewport().setCursor(Qt.ClosedHandCursor)
                return
            grip = self._label_grip()
            if grip and grip.contains(pos):
                self._drag = ("label", pos, self.label_size)
                return
            frame = self._overview_frame()
            if frame and self._overview_grip().contains(pos):
                self._drag = ("resize", pos.x(), self.minimap_w)
                return
            if frame and frame.contains(pos) and self._tool == "zoombox":
                self._drag = ("ovzoom", pos, pos)      # zoom to region, drawn inside the overview
                return
            if frame and frame.contains(pos):
                self._drag = ("navigate",)
                self._navigate_overview(pos)
                return
            if self._tool == "poly" and self.annotations.doc is not None:
                self._drag = ("clickpan", QPointF(pos), e.modifiers(), QPointF(pos), False)
                self._tap_start(pos, e.modifiers())
                return
            if self._tool in DRAW_TOOLS and self.annotations.doc is not None:
                self._sketch_press(pos, e.modifiers())
                return
            if self._tool == "wand" and self.annotations.doc is not None:
                self._wand_press(pos, e.modifiers())
                return
            if self._tool == "ruler" and self.annotations.doc is not None:
                self._ruler_press(pos, e.modifiers())
                return
            if self._tool == "zoombox":
                self._drag = ("vzoom", pos, pos)       # zoom to region, drawn on the slide
                return
            if self._tool == "select" and self.annotations.doc is not None:
                self._select_press(pos, e.modifiers())
                return
            if self._tool == "brush":
                self._cell_press = ("brush", time.monotonic())
                self.cellBrushStarted.emit()
                self._brush_pos = self._to_scene(pos)
                self._move_cell_brush(pos)
                return
            if self._tool == "point":                  # the cell point tool: a click (final on release), or a pan
                self._drag = ("clickpan", QPointF(pos), e.modifiers(), QPointF(pos), False)
                self._tap_start(pos, e.modifiers())
                return
            if self._tool == "lasso" and self.annotations.doc is not None:
                self._lasso = {"pts": [self._to_scene(pos)], "mods": e.modifiers(), "start": QPointF(pos)}
                self.viewport().update()
                return
        if e.button() == Qt.RightButton and not self._both(e):
            self._chord_used = False                # a plain right press: its release may open the menu
            if self.slide:
                self._rpress = QPointF(pos)
                return
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        pos = e.position()
        if self.link is not None:
            self.set_link_cursor(self.link.active, self.mapToScene(pos.toPoint()))
        if self._chord is not None:
            self._chord_move(pos)
            return
        if self._rpress is not None:
            if not (e.buttons() & Qt.RightButton):
                self._rpress = None
            elif (pos - self._rpress).manhattanLength() >= self.RIGHT_DRAG_PX:
                start, self._rpress = self._rpress, None
                self._chord_used = True             # it's a pan: no menu when the button comes up
                self._pan_start(start)
                self._chord_move(pos)
                return
        if self._space and not e.buttons():         # Space held: the pointer alone pans, no press needed
            last, self._space_at = self._space_at, QPointF(pos)
            if last is not None:
                self._stop_glide()
                d = pos - last
                h, v = self.horizontalScrollBar(), self.verticalScrollBar()
                h.setValue(h.value() - round(d.x()))
                v.setValue(v.value() - round(d.y()))
                self._space_at = last + QPointF(round(d.x()), round(d.y()))     # fractions carry over
            return
        self._space_at = None
        if self._brush_pos is not None:
            if e.buttons() & Qt.LeftButton:
                self._move_cell_brush(pos)
            else:
                self.finish_cell_brush()
            return
        if self._drag and self._drag[0] == "resize":
            _, x0, w0 = self._drag
            limit = min(MINIMAP_MAX, self.viewport().width() * 0.5)
            self.minimap_w = max(MINIMAP_MIN, min(limit, w0 + (x0 - pos.x())))
            self.viewport().update()
            self.overviewChanged.emit()
            return
        if self._drag and self._drag[0] == "navigate":
            self._navigate_overview(pos)
            return
        if self._drag and self._drag[0] == "lp":
            self.lp_pos = pos - self._drag[1]
            self._clamp_lp()
            self.viewport().update()
            self._tune_timer.start()
            return
        if self._drag and self._drag[0] == "label":
            _, p0, s0 = self._drag
            d = max(pos.x() - p0.x(), pos.y() - p0.y())
            self.label_size = max(LABEL_MIN, min(LABEL_MAX, s0 + d))
            self.viewport().update()
            self.overviewChanged.emit()
            return
        if self._drag and self._drag[0] == "vzoom":
            self._drag = ("vzoom", self._drag[1], pos)
            self.viewport().update()
            return
        if self._cuts() and self._wand is None and self._sketch is None:
            self.set_cut_alt(self._wand_subtracting(e.modifiers()))    # Alt pressed while over another window
        if self._wand is not None and e.buttons() & Qt.LeftButton:
            self._wand_move(pos, e.modifiers())
        if self._lasso is not None and e.buttons() & Qt.LeftButton:
            sp = self._to_scene(pos)
            last = self._lasso["pts"][-1]
            if (abs(sp.x() - last.x()) + abs(sp.y() - last.y())) * self.transform().m11() >= 2:   # every 2 screen px
                self._lasso["pts"].append(sp)
                self.viewport().update()
            return
        if self._drag and self._drag[0] in ("selpan", "clickpan"):
            _k, start, mods, last, panning = self._drag
            if not e.buttons() & Qt.LeftButton:         # the release was missed: no pan without the button
                self._drag = None
                self._tap_cancel()
                self.viewport().setCursor(self._tool_cursor)
                return
            if not panning and (pos - start).manhattanLength() < 4:
                return                                  # not a drag yet: maybe a click
            self._stop_glide()
            if not panning:
                self._tap_cancel()
                self.viewport().setCursor(Qt.ClosedHandCursor)
            h, v = self.horizontalScrollBar(), self.verticalScrollBar()
            d = pos - last
            h.setValue(h.value() - round(d.x()))
            v.setValue(v.value() - round(d.y()))
            self._drag = (_k, start, mods, QPointF(last.x() + round(d.x()), last.y() + round(d.y())), True)
            return
        if self._drag and self._drag[0] == "shapes":
            if self._cell_grab is not None:
                if (pos - self._drag[1]).manhattanLength() < 4:
                    return                              # not a drag yet: maybe a click
                row, self._cell_grab = self._cell_grab, None
                self.viewport().setCursor(Qt.SizeAllCursor)
                self.cellGrabbed.emit(row)
            a = self._to_scene(self._drag[1])
            b = self._to_scene(pos)
            self.annotations.drag_offset = QPointF(b.x() - a.x(), b.y() - a.y())
            self.viewport().update()
            return
        if self._drag and self._drag[0] == "ovzoom":
            r = self.overview_rect()
            p = QPointF(min(max(pos.x(), r.left()), r.right()), min(max(pos.y(), r.top()), r.bottom()))
            self._drag = ("ovzoom", self._drag[1], p)
            self.viewport().update()
            return
        if self._ruler is not None:
            self._ruler_move(pos, e.modifiers())
        elif self._tool == "ruler" and not e.buttons():
            self._ruler_hover_at(pos)
        if self._sketch is not None:
            self._sketch_move(pos, e.modifiers(), bool(e.buttons() & Qt.LeftButton))
        elif self._tool == "freehand" and not e.buttons():
            self._set_edge_hover(None if self._wand_subtracting(e.modifiers()) else self._edge_target(pos))
        if self.slide and not e.buttons():
            frame, close = self._overview_frame(), self._tuning_close_rect()
            lbl = self.label_rect()
            hover = bool(frame and frame.contains(pos))
            lhover = bool(lbl and lbl.contains(pos))
            if hover != self._mm_hover or lhover != self._lbl_hover:
                self._mm_hover, self._lbl_hover = hover, lhover
                self.viewport().update()
            if frame and self._overview_grip().contains(pos):
                self.viewport().setCursor(Qt.SizeBDiagCursor)
            elif lbl and self._label_grip().contains(pos):
                self.viewport().setCursor(Qt.SizeFDiagCursor)
            elif (frame and frame.contains(pos)) or (close and close.contains(pos)):
                self.viewport().setCursor(Qt.PointingHandCursor)
            elif self.tuning_visible and self._lp_tab_rect().contains(pos):
                self.viewport().setCursor(Qt.OpenHandCursor)
            elif self._tool == "select" and (self._on_selection(pos) or self._cell_under(pos) is not None):
                self.viewport().setCursor(Qt.SizeAllCursor)      # drag to move the selection
            elif self._tool == "ruler" and self._ruler_hover is not None:
                self.viewport().setCursor(Qt.SizeAllCursor)      # drag to adjust or move the measurement
            else:
                self.viewport().setCursor(self._tool_cursor)
        p = self.mapToScene(pos.toPoint())
        k = self.um_per_px() or 1.0                 # pixels when the file has no pixel size
        self.cursorMoved.emit(p.x() * k, p.y() * k)
        super().mouseMoveEvent(e)

    def _double_zooms(self, pos):
        """Whether a double-click here zooms: on the slide itself, with a tool a click doesn't draw with."""
        frame = self._overview_frame()
        return self._tool not in ("poly", "brush", "wand", "ruler") and not (frame and frame.contains(pos))

    def _double_zoom(self, pos):
        """To the scan resolution at `pos`; from there (or closer) back to the whole slide."""
        if self.transform().m11() >= 0.98:
            self.fit(animated=True)
        elif not self._zoom_refused():
            self.animate_to(1.0, self._to_scene(pos))

    def mouseReleaseEvent(self, e):
        dbl, self._dbl = self._dbl, None
        self._release(e)
        if (dbl is not None and e.button() == Qt.LeftButton
                and (e.position() - dbl).manhattanLength() < QApplication.startDragDistance()):
            self.doubleZoomed.emit()
            self._double_zoom(dbl)

    def _release(self, e):
        if e.button() == Qt.RightButton:
            self._rpress = None
        if self._chord is not None:                 # both releases are swallowed; done when both are up
            if not (e.buttons() & (Qt.LeftButton | Qt.RightButton)):
                self._chord = None
                self.viewport().setCursor(Qt.ClosedHandCursor if self._space else self._tool_cursor)
            return
        if self._drag:
            drag, self._drag = self._drag, None
            if drag[0] == "ovzoom":
                a, b = drag[1], drag[2]
                if abs(b.x() - a.x()) > 4 and abs(b.y() - a.y()) > 4:
                    self.zoom_to_rect(QRectF(self._overview_to_scene(a), self._overview_to_scene(b)).normalized())
                else:                                   # a plain click just moves there
                    self._navigate_overview(a)
                self.viewport().update()
            elif drag[0] == "vzoom":
                a, b = drag[1], drag[2]
                if abs(b.x() - a.x()) > 8 and abs(b.y() - a.y()) > 8:   # ignore plain clicks
                    self.zoom_to_rect(QRectF(self._to_scene(a), self._to_scene(b)).normalized())
                self.viewport().update()
            elif drag[0] == "lp":
                self.viewport().setCursor(Qt.OpenHandCursor)
            elif drag[0] == "selpan":
                if drag[4]:                             # it panned: back to the Select tool's pointer
                    self.viewport().setCursor(self._tool_cursor)
                    d = drag[3] - drag[1]
                    sessionlog.log("pan", f"Select drag: {d.x():+.0f}, {d.y():+.0f} screen px")
                elif not self._second_press:            # a click: pick what is there
                    p = self._to_scene(drag[1])
                    self.shapeClicked.emit(p.x(), p.y(), self._pick_tol(), drag[2])
            elif drag[0] == "clickpan":
                if drag[4]:
                    self.viewport().setCursor(self._tool_cursor)
                else:
                    self._tap_finish()
            elif drag[0] == "shapes":
                off = self.annotations.drag_offset
                self.annotations.drag_offset = QPointF(0, 0)
                moved = ((e.position() - drag[1]).manhattanLength() >= 3     # a plain click doesn't move
                         and self._cell_grab is None)
                self.viewport().update()
                if moved and (off.x() or off.y()):
                    self.selectionMoved.emit(off.x(), off.y())
                elif not moved and drag[2] and not self._second_press:
                    p = self._to_scene(drag[1])
                    self.shapeClicked.emit(p.x(), p.y(), self._pick_tol(), e.modifiers())
            return
        if self._brush_pos is not None and e.button() == Qt.LeftButton:
            self._move_cell_brush(e.position())
            self.finish_cell_brush()
            return
        if self._wand is not None and e.button() == Qt.LeftButton:
            self._wand_move(e.position(), e.modifiers())
            self.finish_wand()
            return
        if self._lasso is not None and e.button() == Qt.LeftButton:
            las, self._lasso = self._lasso, None
            self.viewport().update()
            far = (e.position() - las["start"]).manhattanLength() >= 6
            g = anno.polygon([(p.x(), p.y()) for p in las["pts"]]) if far and len(las["pts"]) >= 3 else None
            if g is None or g.is_empty:              # a click, not a loop: pick like the Select tool
                p = self._to_scene(las["start"])
                self.shapeClicked.emit(p.x(), p.y(), self._pick_tol(), las["mods"])
            else:
                self.lassoDrawn.emit(g, las["mods"])
            return
        if self._ruler is not None and e.button() == Qt.LeftButton:
            self._ruler_release(e.position(), e.modifiers())
            return
        sk = self._sketch
        if sk is not None and e.button() == Qt.LeftButton and sk["tool"] != "poly":
            self._sketch_move(e.position(), e.modifiers(), False)
            self.finish_sketch()
            return
        super().mouseReleaseEvent(e)

    # ----- a click shown on the press -------------------------------------
    # A touchpad tap reports its release about 0.2 s after the press, so waiting for it feels slow. What a Cell
    # point or Polygon click will do is therefore drawn on the press; it counts on release, or is taken back
    # without a trace (no undo step, nothing saved) if the press turns out to be a pan.
    def _tap_start(self, pos, mods):
        p = self._to_scene(pos)
        tap = self._tap = {"tool": self._tool, "t": time.monotonic(), "shown": None, "at": p, "did": None}
        if self._tool == "point":
            if 0 <= p.x() < self.slide.width and 0 <= p.y() < self.slide.height:
                tap["did"] = "point"
                self.cellPressed.emit(p.x(), p.y())
        else:
            sk = self._sketch
            if sk is not None and self._closes_poly(sk, pos):
                tap["did"] = "close"
                sk["cur"] = QPointF(sk["pts"][0])       # drawn closed; it becomes a shape on release
            else:
                self._sketch_press(pos, mods)
                tap["did"] = self._press_added
            tap["sketch"] = self._sketch
        self.viewport().update()

    def _closes_poly(self, sk, pos):
        first = self.mapFromScene(sk["pts"][0])
        return len(sk["pts"]) >= 3 and (QPointF(first) - QPointF(pos)).manhattanLength() <= CLOSE_PX

    def _tap_cancel(self):
        """The press isn't a click after all: take back what it showed."""
        tap, self._tap = self._tap, None
        if tap is None:
            return
        self._ghost = None
        if tap["did"] == "point":
            self.cellPressCancelled.emit()
        elif self._sketch is not None and self._sketch is tap.get("sketch"):
            if tap["did"] == "new":
                self._sketch = None
            elif tap["did"] == "corner" and len(self._sketch["pts"]) > 1:
                self._sketch["pts"].pop()
        self._press_added = None
        self.viewport().update()

    def _tap_finish(self):
        """The release of a click: what the press showed now counts."""
        tap, self._tap = self._tap, None
        if tap is None:
            return
        held = (time.monotonic() - tap["t"]) * 1000
        shown = "not drawn before the release" if tap["shown"] is None else f"drawn {tap['shown']:.0f} ms after the press"
        if tap["did"] == "point":
            self.cellPointed.emit(tap["at"].x(), tap["at"].y())
        elif tap["did"] == "close" and self._sketch is not None and self._sketch is tap["sketch"]:
            self.finish_sketch()
        self._ghost = None
        self.viewport().update()
        sessionlog.log("tap", f"tool {tap['tool']}: {shown}, released after {held:.0f} ms")

    def show_ghost(self, x, y, color):
        """The dot a Cell point press will place, drawn like a real one until the release."""
        self._ghost = (x, y, QColor(color))
        self.viewport().update()

    def _draw_ghost(self, painter):
        if self._ghost is None:
            return
        x, y, color = self._ghost
        mpp = (self.cells.mpp if self.cells is not None else None) or getattr(self.slide, "mpp", None) or 0.25
        k = self.devicePixelRatioF()
        dev = self.transform().m11() * k
        if self.CELL_RADIUS_UM / mpp * dev < gpu_mod.GpuSlideLayer.DOTS_FROM:
            return                                      # zoomed out too far for dots
        r = gpu_mod.dot_radius_px(self.CELL_RADIUS_UM, self.CELL_MIN_DIAMETER_UM, mpp, dev) / k
        c = self.viewportTransform().map(QPointF(x, y))
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing)
        w = r * 0.25                                    # the dark rim of the dot shader
        painter.setPen(QPen(QColor.fromRgbF(color.redF() * 0.4, color.greenF() * 0.4, color.blueF() * 0.4), w))
        painter.setBrush(color if self.cell_fill else Qt.NoBrush)
        painter.drawEllipse(c, r - w / 2, r - w / 2)
        painter.restore()

    def mouseDoubleClickEvent(self, e):
        if self._chord is not None:
            return
        if self.slide and self._both(e):            # a quick second left + right: pan, not double-click
            self._chord_start(e)
            return
        if self.slide and e.button() == Qt.LeftButton and not self._space and self._double_zooms(e.position()):
            pos = QPointF(e.position())             # zooms on release, unless it turns into a drag
            if self._tool in ("pan", "select"):
                self.mousePressEvent(e)
            elif self._tool == "point":             # a drag pans; the second click places nothing
                self._drag = ("clickpan", QPointF(pos), e.modifiers(), QPointF(pos), False)
            self._second_press, self._dbl = True, pos
            return
        # Qt calls a quick second press a double-click: it still starts a pan, or a drag with the Select tool
        if self.slide and (e.button() == Qt.RightButton
                           or e.button() == Qt.LeftButton and (self._space or self._tool in ("select", "point"))):
            self.mousePressEvent(e)
            self._second_press = True
            return
        sk = self._sketch
        if sk is not None and sk["tool"] == "poly":
            # normally the double-click's first click already added the last corner; add it if not
            last = QPointF(self.mapFromScene(sk["pts"][-1]))
            if (last - e.position()).manhattanLength() > CLOSE_PX:
                sk["pts"].append(self._to_scene(e.position()))
            self.finish_sketch()
            return
        super().mouseDoubleClickEvent(e)

    def contextMenuEvent(self, e):
        """Right-click with the Select tool: the menu for the shape under the pointer (or the selection)."""
        if self._chord_used or self._chord is not None:
            self._chord_used = False                # the end of a left + right pan, not a right-click
            return
        if self._tool == "ruler" and self.slide and self.annotations.doc is not None:
            self.ruler_menu(e.globalPos(), QPointF(e.pos()))
            return
        if self._tool in ("select", "lasso") and self.slide and self.annotations.doc is not None:
            if self.ruler_menu(e.globalPos(), QPointF(e.pos())):
                return
            p = self._to_scene(QPointF(e.pos()))
            self.shapeMenuRequested.emit(p.x(), p.y(), self._pick_tol(), e.globalPos())
            return
        if self.slide and self._sketch is None and self._wand is None and self.annotations.doc is not None:
            p = self._to_scene(QPointF(e.pos()))
            self.itemMenuRequested.emit(p.x(), p.y(), self._pick_tol(), e.globalPos())
            return
        super().contextMenuEvent(e)

    def keyReleaseEvent(self, e):
        if e.key() == Qt.Key_Alt:
            self.set_cut_alt(False)
        super().keyReleaseEvent(e)

    def focusOutEvent(self, e):
        self.finish_cell_brush()
        self.set_cut_alt(False)
        super().focusOutEvent(e)

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Alt and self._cuts():
            self.set_cut_alt(True)
        if e.key() == Qt.Key_Escape and self.results.region:
            self.set_region_outline([])
        if e.key() == Qt.Key_Escape and self._tool == "ruler" and self.cancel_ruler():
            return
        if e.key() == Qt.Key_Escape and self._wand is not None:
            self.cancel_wand()                      # drop the wand stroke
            return
        if e.key() == Qt.Key_Escape and self._lasso is not None:
            self._lasso = None                      # drop the loop being drawn
            self.viewport().update()
            return
        if e.key() == Qt.Key_Escape and self._sketch is None and self._tool in ("select", "lasso", "wand"):
            self.selectionCleared.emit()
            return
        sk = self._sketch
        if sk is not None:
            if e.key() == Qt.Key_Escape:
                self.cancel_sketch()
                return
            if sk["tool"] == "poly" and e.key() in (Qt.Key_Return, Qt.Key_Enter):
                self.finish_sketch()
                return
            if sk["tool"] == "poly" and e.key() == Qt.Key_Backspace:
                if len(sk["pts"]) > 1:
                    sk["pts"].pop()
                else:
                    self.cancel_sketch()
                self.viewport().update()
                return
        super().keyPressEvent(e)

    # ----- Select tool -------------------------------------------------
    PICK_PX = 5                  # a click this close to a shape's outline (screen px) picks it

    def _pick_tol(self):
        return self.PICK_PX / max(1e-9, self.transform().m11())

    def _edge_target(self, pos):
        """The active layer's shape whose outer outline passes within the pick distance of a viewport point (the
        one the freehand tool would reshape from there): (layer index, Annotation), the nearest, or None."""
        doc = self.annotations.doc
        if doc is None or not doc.layers or self.slide is None:
            return None
        layer = doc.layers[doc.active]
        if not layer.shown or not layer.annos:
            return None
        p = self._to_scene(pos)
        tol = self._pick_tol()
        best = None
        for _li, a in doc.hit(p.x(), p.y(), tol, layer=doc.active):
            near = anno.edge_near(a.geom, p.x(), p.y(), tol)
            if near is not None and (best is None or near[1] < best[0]):
                best = (near[1], a)
        return (doc.active, best[1]) if best is not None else None

    def _set_edge_hover(self, target):
        """Show (or stop showing) which outline the freehand tool is over: what a stroke from here would reshape."""
        old = self._edge_hover
        if (old is None) != (target is None) or (old is not None and old[1] is not target[1]):
            self._edge_hover = target
            self.viewport().update()

    def _cell_under(self, pos):
        """The cell whose dot (as drawn) is under a viewport point, or None."""
        if not self.cell_dots_visible():
            return None
        p = self._to_scene(pos)
        dev = self.transform().m11() * self.devicePixelRatioF()
        r = gpu_mod.dot_radius_px(self.CELL_RADIUS_UM, self.CELL_MIN_DIAMETER_UM, self.cells.mpp or 0.25, dev) / dev
        return self.cells.pick(p.x(), p.y(), max(r, 3 / max(1e-9, self.transform().m11())), self.cell_threshold)

    def _on_selection(self, pos):
        """Whether a viewport point is on (or within PICK_PX of) a selected cell, shape or measurement."""
        if len(self.cell_selection):
            c = self._cell_under(pos)
            if c is not None and c in self.cell_selection:
                return True
        hit = self._ruler_hit(pos)
        if hit is not None and any(self._rulers()[hit[0]] is r for r in self.selected_rulers()):
            return True
        if not self.annotations.highlight:
            return False
        p = self._to_scene(pos)
        pt = shapely.Point(p.x(), p.y())
        tol = self._pick_tol()
        return any(g.distance(pt) <= tol for g in self.annotations.highlight)

    def _select_press(self, pos, mods):
        """Left press with the Select tool: on the selection or a cell's dot (no Shift / Ctrl), start moving it;
        anywhere else wait: a drag pans the view (the hand cursor while it does), a click picks what is under
        the pointer on release (MainWindow decides)."""
        plain = not (mods & (Qt.ShiftModifier | Qt.ControlModifier))
        if plain and self._on_selection(pos):
            # a click (no drag) on the selection still picks, on release: e.g. a smaller shape inside it
            self._drag = ("shapes", QPointF(pos), True)
            self.annotations.drag_offset = QPointF(0, 0)
            self.viewport().setCursor(Qt.SizeAllCursor)
            return
        cell = self._cell_under(pos) if plain and self._ruler_hit(pos) is None else None
        if cell is not None:
            self._drag = ("shapes", QPointF(pos), True)
            self._cell_grab = cell                      # selected once it is dragged
            return
        self._drag = ("selpan", QPointF(pos), mods, QPointF(pos), False)

    MOVING_DOTS = 3000             # selected cells drawn at their new place while dragged, at most

    def _draw_moving_cells(self, painter):
        """While the selection is dragged: its cells where they would land (they stay put until dropped)."""
        off = self.annotations.drag_offset
        if not (self._drag and self._drag[0] == "shapes" and len(self.cell_selection) and (off.x() or off.y())
                and self.cell_dots_visible()):
            return
        cs, rows = self.cells, self.cell_selection[:self.MOVING_DOTS]
        k = self.devicePixelRatioF()
        r = gpu_mod.dot_radius_px(self.CELL_RADIUS_UM, self.CELL_MIN_DIAMETER_UM, cs.mpp or 0.25,
                                  self.transform().m11() * k) / k
        colors = self._cell_colors(cs)
        vt = self.viewportTransform()
        painter.save()
        painter.setPen(QPen(QColor(255, 255, 255, 245), 2))
        for x, y, c in zip(cs.data["x"][rows].tolist(), cs.data["y"][rows].tolist(), cs.data["cls"][rows].tolist()):
            painter.setBrush(QColor.fromRgbF(*colors[min(c, len(colors) - 1)][:3]))
            painter.drawEllipse(vt.map(QPointF(x + off.x(), y + off.y())), r + 1, r + 1)
        painter.restore()

    # ----- drawing annotation shapes -------------------------------------
    def _to_scene(self, pos):
        """Viewport point -> slide pixels, without rounding to whole screen pixels."""
        return self.viewportTransform().inverted()[0].map(QPointF(pos))

    def _sketch_press(self, pos, mods):
        sp = self._to_scene(pos)
        sk = self._sketch
        cut = self._wand_subtracting(mods)          # Alt at the (first) press: this shape cuts
        if self._tool == "poly":
            if sk is None:
                self._sketch = {"tool": "poly", "pts": [sp], "cur": sp, "shift": False, "cut": cut}
                self._press_added = "new"
            else:
                if self._closes_poly(sk, pos):
                    self._press_added = None
                    self.finish_sketch()
                    return
                sk["pts"].append(sp)
                sk["cur"] = sp
                self._press_added = "corner"
        else:
            self._sketch = {"tool": self._tool, "pts": [sp], "cur": sp, "shift": bool(mods & Qt.ShiftModifier),
                            "cut": cut}
            if self._tool == "freehand" and not cut:
                # started on an outline of the active layer: drawn to the outline again, it reshapes that shape
                self._sketch["edit"] = self._edge_target(pos)
            self._set_edge_hover(None)
            self._press_added = "new"
        self.viewport().update()

    def _sketch_move(self, pos, mods, pressed):
        sk = self._sketch
        sp = self._to_scene(pos)
        sk["cur"] = sp
        sk["shift"] = bool(mods & Qt.ShiftModifier)
        if sk["tool"] == "freehand" and pressed:
            last = sk["pts"][-1]
            k = self.transform().m11()
            if (abs(sp.x() - last.x()) + abs(sp.y() - last.y())) * k >= 2:   # a point every 2 screen px
                sk["pts"].append(sp)
        self.viewport().update()

    def cancel_sketch(self):
        self._sketch = None
        self.viewport().update()

    def _sketch_box(self, sk):
        """Rectangle / oval: the dragged box, a square when Shift is held."""
        a, b = sk["pts"][0], sk["cur"]
        dx, dy = b.x() - a.x(), b.y() - a.y()
        if sk["shift"]:
            m = max(abs(dx), abs(dy))
            dx, dy = math.copysign(m, dx or 1), math.copysign(m, dy or 1)
        return QRectF(a, QPointF(a.x() + dx, a.y() + dy)).normalized()

    def sketch_geometry(self, sk=None):
        """The shape being drawn, as a shapely geometry in slide pixels (clipped to the slide)."""
        sk = sk or self._sketch
        t = sk["tool"]
        if t in ("rect", "oval"):
            r = self._sketch_box(sk)
            g = (anno.rectangle(r.left(), r.top(), r.right(), r.bottom()) if t == "rect" else
                 anno.ellipse(r.center().x(), r.center().y(), r.width() / 2, r.height() / 2))
        else:
            pts = [(p.x(), p.y()) for p in sk["pts"]]
            if t == "freehand":
                pts.append((sk["cur"].x(), sk["cur"].y()))
            tol = 0.5 / max(1e-9, self.transform().m11()) if t == "freehand" else 0.0
            g = anno.polygon(pts, simplify=tol)
        if self.slide is not None and not g.is_empty:
            g = anno.polygonal(g.intersection(anno.box(0, 0, self.slide.width, self.slide.height)))
        return g

    def finish_sketch(self):
        sk, self._sketch = self._sketch, None
        self.viewport().update()
        if sk is None:
            return None
        if sk.get("edit") is not None:                 # freehand from an outline back to it: reshape that shape
            li, a = sk["edit"]
            new = anno.reshape_outline(a.geom, [(p.x(), p.y()) for p in sk["pts"]] + [(sk["cur"].x(), sk["cur"].y())],
                                       self._pick_tol())
            if new is not None and not new.is_empty:
                self.shapeReshaped.emit(li, a, new)
                return new
        g = self.sketch_geometry(sk)
        if g.is_empty:
            return None
        x0, y0, x1, y1 = g.bounds
        k = self.transform().m11()
        if (x1 - x0) * k < MIN_SHAPE_PX or (y1 - y0) * k < MIN_SHAPE_PX:
            return None
        if sk.get("cut"):
            self.shapeCut.emit(g)                      # Alt: cut out of the active layer's shapes
        else:
            self.annotationDrawn.emit(g, DRAW_TOOLS[sk["tool"]])
        return g

    # ----- Wand tool -------------------------------------------------------
    WAND_STEP = 2                # screen px the pointer moves before the wand brushes again

    def view_image(self):
        """The slide as the view shows it now, at the screen's own resolution (device pixels: 1.5 per
        interface point at 150 % scaling): an RGB array, drawn from the tiles already in memory (the same
        tiles, placeholders and colors as on screen, pixel for pixel), where in it the slide is (a bool
        array), and the device pixels per interface point."""
        vp = self.viewport()
        dpr = self.devicePixelRatioF()
        w, h = vp.width(), vp.height()
        W, H = max(1, int(round(w * dpr))), max(1, int(round(h * dpr)))
        img = QImage(W, H, QImage.Format_RGB888)
        img.setDevicePixelRatio(dpr)
        img.fill(QColor(255, 255, 255))
        s = self.slide
        world = self.viewportTransform()
        full = QRectF(0, 0, s.width, s.height)
        exposed = world.inverted()[0].mapRect(QRectF(0, 0, w, h)).intersected(full)
        if not exposed.isEmpty():
            p = QPainter(img)
            p.setWorldTransform(world)
            level = s.level_for(1.0 / max(1e-9, world.m11() * dpr))
            self.tile_item._draw(p, world, exposed, level, False, dpr)
            p.end()
        rgb = wsi.qimage_array(img).copy()
        r = world.mapRect(full)
        valid = np.zeros((H, W), bool)
        x0, y0 = max(0, int(math.ceil(r.left() * dpr))), max(0, int(math.ceil(r.top() * dpr)))
        x1, y1 = min(W, int(r.right() * dpr)), min(H, int(r.bottom() * dpr))
        if x1 > x0 and y1 > y0:
            valid[y0:y1, x0:x1] = True
        return rgb, valid, dpr

    def screenshot(self, label=True):
        """Everything the viewer shows, as a QImage at the screen's own resolution: the slide, analysis
        results, cells, annotations, the scale bar, slide label and overview, a shape being drawn. Not the
        floating toolbars: they are the viewer's own children, not the viewport's. None without a slide.
        label=False leaves the slide label (it can name the patient) out."""
        if not self.slide:
            return None
        from PySide6.QtCore import QSize
        from PySide6.QtGui import QRegion
        from PySide6.QtWidgets import QWidget
        vp = self.viewport()
        dpr = vp.devicePixelRatioF()
        size = QSize(max(1, round(vp.width() * dpr)), max(1, round(vp.height() * dpr)))
        img = QImage(size, QImage.Format_ARGB32_Premultiplied)
        img.fill(QColor(theme.CANVAS))
        if self.gpu_active():                          # the slide (and what the GPU draws over it), underneath
            under = self.gpu.grabFramebuffer()
            if not under.isNull():
                p = QPainter(img)
                p.drawImage(QRectF(0, 0, size.width(), size.height()), under)
                p.end()
        img.setDevicePixelRatio(dpr)
        # then the viewport as it paints itself (on the CPU path the slide too), without its own background
        shown, self.show_label = self.show_label, self.show_label and label
        try:
            vp.render(img, QPoint(), QRegion(), QWidget.RenderFlag.DrawChildren)
        finally:
            self.show_label = shown
        img.setDevicePixelRatio(1.0)
        return img.convertToFormat(QImage.Format_RGB32)

    @staticmethod
    def _wand_subtracting(mods):
        """Alt held: a wand stroke takes its selection out of the last wand shape, and a drawing tool cuts its
        shape out of the active layer (as in image editors' selection tools). Only Alt: Ctrl does nothing."""
        return bool(mods & Qt.AltModifier)

    def _cuts(self):
        """Whether the picked tool can cut with Alt (the wand and the drawing tools)."""
        return self._tool == "wand" or self._tool in DRAW_TOOLS


    def set_cut_alt(self, on):
        """Alt pressed / let go with the wand or a drawing tool picked: the pointer shows a minus (and with the
        wand the shape a stroke would subtract from is outlined): what will happen, before it happens."""
        on = bool(on) and self._cuts() and self.slide is not None
        if on == self._cut_alt:
            return
        self._cut_alt = on
        self._update_tool_cursor()
        self.viewport().update()

    @staticmethod
    def _draw_ants(painter, path, width=1.3):
        """A dashed black and white outline (a selection's look): white dashes over a black line, from 1-px
        lines (see annotation_item.thin_outline: wider pens froze the window on big shapes)."""
        thin_outline(painter, [path], QColor(0, 0, 0, 200), QColor(255, 255, 255, 240), width + 0.6, width,
                     (5, 5))

    def _draw_lasso(self, painter):
        """The lasso being drawn: a closed loop, dashed white over a dark line, lightly filled."""
        las = self._lasso
        if las is None or len(las["pts"]) < 2:
            return
        vt = self.viewportTransform()
        poly = QPolygonF([vt.map(p) for p in las["pts"]])
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(255, 255, 255, 26))
        painter.drawPolygon(poly)
        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(QColor(0, 0, 0, 150), 3.0, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        painter.drawPolygon(poly)
        dash = QPen(QColor(255, 255, 255, 235), 1.4, Qt.DashLine, Qt.RoundCap, Qt.RoundJoin)
        dash.setDashPattern([4, 3])
        painter.setPen(dash)
        painter.drawPolygon(poly)                      # closed: the last point joins the first
        painter.restore()

    def _draw_sketch(self, painter):
        """The shape being drawn, in viewport coordinates: in the layer's color; a cut (Alt) shaded white with a
        dashed black and white outline, the look of the wand's subtract (a selection, not a shape)."""
        sk = self._sketch
        doc = self.annotations.doc
        edge = sk.get("edit") if sk is not None else self._edge_hover
        if edge is not None and doc is not None and self._tool == "freehand":
            # the outline to be reshaped: drawn bolder (white over a dark edge), so it's clear which one
            painter.save()
            painter.setRenderHint(QPainter.Antialiasing)
            path = QPainterPath()
            for poly in getattr(edge[1].geom, "geoms", [edge[1].geom]):
                path.addPolygon(QPolygonF([QPointF(x, y) for x, y in poly.exterior.coords]))
            path = self.viewportTransform().map(path)
            for col, w in ((QColor(0, 0, 0, 170), 5.0), (QColor(255, 255, 255, 235), 2.4)):
                painter.setPen(QPen(col, w, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
                painter.setBrush(Qt.NoBrush)
                painter.drawPath(path)
            painter.restore()
        if sk is None or doc is None:
            return
        vt = self.viewportTransform()
        t = sk["tool"]
        if sk.get("cut"):
            if t in ("rect", "oval"):
                path = QPainterPath()
                r = vt.mapRect(self._sketch_box(sk))
                path.addRect(r) if t == "rect" else path.addEllipse(r)
            else:
                path = QPainterPath()
                path.addPolygon(QPolygonF([vt.map(p) for p in sk["pts"]] + [vt.map(sk["cur"])]))
                if t == "freehand":
                    path.closeSubpath()
            painter.save()
            painter.setRenderHint(QPainter.Antialiasing)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(255, 255, 255, 90))
            painter.drawPath(path)
            self._draw_ants(painter, path, 1.5)
            if t == "poly":
                first = vt.map(sk["pts"][0])
                near = len(sk["pts"]) >= 3 and (first - vt.map(sk["cur"])).manhattanLength() <= CLOSE_PX
                painter.setPen(QPen(QColor(0, 0, 0, 200), 1.2))
                painter.setBrush(QColor(255, 255, 255))
                painter.drawEllipse(first, 5 if near else 3.5, 5 if near else 3.5)
            painter.restore()
            return
        color = QColor(doc.layers[doc.active].color) if doc.layers else QColor(theme.SLIDE_TEXT)
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing)
        fill = QColor(color)
        fill.setAlpha(40)
        for col, w, under in ((QColor(0, 0, 0, 150), 3.6, True), (color, 1.8, False)):
            pen = QPen(col, w, Qt.SolidLine)
            pen.setJoinStyle(Qt.RoundJoin)
            pen.setCapStyle(Qt.RoundCap)
            painter.setPen(pen)
            painter.setBrush(Qt.NoBrush if under else fill)
            if t in ("rect", "oval"):
                r = vt.mapRect(self._sketch_box(sk))
                painter.drawRect(r) if t == "rect" else painter.drawEllipse(r)
            else:
                pts = [vt.map(p) for p in sk["pts"]] + [vt.map(sk["cur"])]
                painter.drawPolyline(QPolygonF(pts))
                if t == "poly":
                    painter.setBrush(color if not under else Qt.NoBrush)
                    first = pts[0]
                    near = len(sk["pts"]) >= 3 and (first - pts[-1]).manhattanLength() <= CLOSE_PX
                    painter.drawEllipse(first, 5 if near else 3.5, 5 if near else 3.5)
        painter.restore()

    def drawBackground(self, painter, rect):
        """The dark canvas, filled only around the slide (the slide layer covers the rest)."""
        self.frame_stats = {"t0": time.perf_counter()}
        self.paints = getattr(self, "paints", 0) + 1
        if self.gpu_active():
            return                                     # see-through: the GPU layer fills the canvas
        bg = QColor(theme.CANVAS)
        sl = self.slide
        covered = sl is not None and not getattr(sl, "error", None) and (not sl.is_real or not sl.thumb_pixmap().isNull())
        if not covered:
            painter.fillRect(rect, bg)
            return
        inner = rect.intersected(QRectF(0, 0, sl.width, sl.height))
        if inner.isEmpty():
            painter.fillRect(rect, bg)
            return
        for r in (QRectF(rect.left(), rect.top(), rect.width(), inner.top() - rect.top()),
                  QRectF(rect.left(), inner.bottom(), rect.width(), rect.bottom() - inner.bottom()),
                  QRectF(rect.left(), inner.top(), inner.left() - rect.left(), inner.height()),
                  QRectF(inner.right(), inner.top(), rect.right() - inner.right(), inner.height())):
            if r.width() > 0 and r.height() > 0:
                painter.fillRect(r.adjusted(-1, -1, 1, 1), bg)

    def drawForeground(self, painter, rect):
        fs = getattr(self, "frame_stats", None)
        if fs is not None:
            fs["t_fg"] = time.perf_counter()
        try:
            self._draw_foreground(painter, rect)
            if self._tap is not None and self._tap["shown"] is None:
                self._tap["shown"] = (time.monotonic() - self._tap["t"]) * 1000
        finally:
            if fs is not None:
                fs["fg_ms"] = (time.perf_counter() - fs["t_fg"]) * 1000
                fs["frame_ms"] = (time.perf_counter() - fs["t0"]) * 1000

    def _draw_foreground(self, painter, rect):
        painter.save()
        painter.resetTransform()
        painter.setRenderHint(QPainter.Antialiasing)
        vw, vh = self.viewport().width(), self.viewport().height()
        if not self.slide:
            self._draw_empty(painter, vw, vh)
            painter.restore()
            return
        self._draw_sketch(painter)
        self._draw_rulers(painter)
        self._draw_moving_cells(painter)
        self._draw_ghost(painter)
        self._draw_wand(painter)
        if self._tool == "wand" and self._wand is None:
            self._wand_prep_timer.start()            # prepare the view for the wand once it has been still a moment
        self._draw_lasso(painter)
        if self._drag and self._drag[0] == "vzoom":     # zoom to region: same look as in the overview
            pen = QPen(QColor(255, 255, 255, 235), 1.25, Qt.DashLine)
            pen.setDashPattern([4, 3])
            painter.setPen(pen)
            painter.setBrush(QColor(255, 255, 255, 30))
            painter.drawRect(QRectF(self._drag[1], self._drag[2]).normalized())
        if getattr(self, "show_run_scope", False):
            bounds = self.viewportTransform().mapRect(QRectF(0, 0, self.slide.width, self.slide.height))
            bounds = bounds.intersected(QRectF(0, 0, vw, vh)).adjusted(2, 2, -2, -2)
            if not bounds.isEmpty():
                painter.setBrush(Qt.NoBrush)
                painter.setPen(QPen(QColor("#101418"), 3))
                painter.drawRect(bounds)
                painter.setPen(QPen(QColor("#66cdd1"), 1.25, Qt.DashLine))
                painter.drawRect(bounds)
        if self.tuning_visible:
            self._draw_tuning(painter)
        if self._cell_hint is not None:
            self._draw_cell_hint(painter, vw, vh)
        if self.link is not None:
            from .link_panes import draw_pane_caption
            draw_pane_caption(painter, vw, self.slide.name, self.link.active == 0, True)
        if self.link is None or self.link.active == linked.bottom_left(len(self.link.slides)):
            self._draw_scalebar(painter, vh)           # registered slides: one bar, in the bottom-left pane
        if self.link is not None:
            self._draw_link_marks(painter, vw, vh)
        if self.show_label:
            def label(p):
                k = self.label_size / LABEL_SIZE          # the sticker is drawn at base size, then scaled
                p.translate(MARGIN, MARGIN)
                p.scale(k, k)
                p.translate(-MARGIN, -MARGIN)
                self._draw_label(p)
            self._blit_cached(painter, ("label", id(self.slide), round(self.label_size)),
                              QRectF(MARGIN, MARGIN, self.label_size, self.label_size), label)
            if self._lbl_hover or (self._drag and self._drag[0] == "label"):
                self._draw_grip(painter, self._label_grip(), corner="br")
        if self.show_minimap and self.slide:
            self._draw_minimap(painter, vw)
        painter.restore()

    def show_cell_hint(self, cell_px, text, ms=3000):
        """Show for `ms` how big one cell of a model's map is (`cell_px` slide px): one square at its true size in
        the middle of the view, `text` under it (the Train tab's Resolution list)."""
        if not hasattr(self, "_cell_hint_timer"):
            self._cell_hint_timer = QTimer(self, singleShot=True, timeout=self.hide_cell_hint)
        self._cell_hint = (float(cell_px), text)
        self._cell_hint_timer.start(ms)
        self.viewport().update()

    def hide_cell_hint(self):
        self._cell_hint = None
        self.viewport().update()

    def _draw_cell_hint(self, painter, vw, vh):
        cell_px, text = self._cell_hint
        s = cell_px * self.transform().m11()             # one map square on screen, at its true size
        if s < 4:
            text += ", zoom in"
        x0, y0 = vw / 2 - s / 2, vh / 2 - s / 2
        if s >= 4:
            r = QRectF(x0, y0, s, s)
            painter.setBrush(Qt.NoBrush)
            for pen in (QPen(QColor(0, 0, 0, 160), 3.0), QPen(QColor(255, 255, 255, 240), 1.4)):   # dark under
                pen.setJoinStyle(Qt.MiterJoin)                                                    # white: shows on
                painter.setPen(pen)                                                               # any tissue
                painter.drawRect(r)
        painter.setFont(theme.font(11, QFont.Medium))
        w = painter.fontMetrics().horizontalAdvance(text) + 20
        self._draw_chip(painter, vw / 2 - w / 2, min(vh - 34, vh / 2 + max(s, 0) / 2 + 10), text)

    OVERLAY_PAD = 8                 # room around a cached overlay for its soft shadow

    def _blit_cached(self, painter, key, rect, draw):
        """Draw an overlay from a cached image, rendering it only when `key` changes.

        Floating panels (label, overview, scale bar) with their soft shadows take several ms to
        draw on a high-DPI screen; redrawn on every pan or zoom frame, that cost adds up."""
        cache = self.__dict__.setdefault("_overlay_cache", {})
        dpr = self.devicePixelRatioF()
        full = (key, round(rect.width(), 1), round(rect.height(), 1), dpr)
        pm = cache.get(full)
        m = self.OVERLAY_PAD
        if pm is None:
            if len(cache) > 48:
                cache.clear()
            pm = QPixmap(int((rect.width() + 2 * m) * dpr) + 1, int((rect.height() + 2 * m) * dpr) + 1)
            pm.setDevicePixelRatio(dpr)
            pm.fill(Qt.transparent)
            p = QPainter(pm)
            p.setRenderHint(QPainter.Antialiasing)
            p.setRenderHint(QPainter.SmoothPixmapTransform)
            p.translate(m - rect.x(), m - rect.y())
            draw(p)
            p.end()
            cache[full] = pm
        painter.drawPixmap(QPointF(rect.x() - m, rect.y() - m), pm)

    def _draw_grip(self, painter, g, corner):
        """Resize grip: two short diagonal strokes in a corner, dark-outlined so they show on any color."""
        for col, w in ((QColor(0, 0, 0, 140), 3.0), (QColor(255, 255, 255, 210), 1.2)):
            pen = QPen(col, w)
            pen.setCapStyle(Qt.RoundCap)
            painter.setPen(pen)
            for d in (6, 11):
                if corner == "bl":
                    painter.drawLine(QPointF(g.left() + 5, g.bottom() - 5 - d), QPointF(g.left() + 5 + d, g.bottom() - 5))
                else:
                    painter.drawLine(QPointF(g.right() - 5, g.bottom() - 5 - d), QPointF(g.right() - 5 - d, g.bottom() - 5))

    def _draw_tuning(self, painter):
        """Live Preview: a square with an alternating black/white dashed border and a tab on top; an AI model's
        preview inside it (clipped to the box), with a note along its bottom."""
        r = self.tuning_screen_rect()
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(255, 255, 255, 14))
        painter.drawRect(r)
        if self.lp_image is not None and self.lp_rect is not None:
            painter.save()
            painter.setClipRect(r)
            tl = self.mapFromScene(self.lp_rect.topLeft())
            br = self.mapFromScene(self.lp_rect.bottomRight())
            painter.setRenderHint(QPainter.SmoothPixmapTransform, False)    # the model's own grid, as it is
            painter.drawImage(QRectF(QPointF(tl), QPointF(br)), self.lp_image)
            painter.restore()
        if self.lp_note:
            painter.setFont(theme.font(10.5))
            fm = painter.fontMetrics()
            text = fm.elidedText(self.lp_note, Qt.ElideRight, int(r.width() - 16))
            nb = QRectF(r.left() + 4, r.bottom() - 24, fm.horizontalAdvance(text) + 12, 20)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(12, 13, 15, 215))
            painter.drawRoundedRect(nb, 4, 4)
            painter.setPen(QColor(theme.SLIDE_TEXT))
            painter.drawText(nb.adjusted(6, 0, -6, 0), Qt.AlignVCenter | Qt.AlignLeft, text)
        # tab first, so the dashed border runs across its bottom edge (in front of it)
        t = self._lp_tab_rect()
        path = QPainterPath()
        rad = 8
        path.moveTo(t.left() - 1.25, t.bottom() + 1.25)
        path.lineTo(t.left() - 1.25, t.top() + rad)
        path.quadTo(t.left() - 1.25, t.top(), t.left() + rad, t.top())
        path.lineTo(t.right() - rad, t.top())
        path.quadTo(t.right(), t.top(), t.right(), t.top() + rad)
        path.lineTo(t.right(), t.bottom() + 1.25)
        path.closeSubpath()
        # drawn like the floating panels (Display histograms): toolbar fill and edge, grip dots where it drags,
        # a small-capitals title, the red dot = live, the shared close icon
        painter.setPen(QPen(QColor(theme.HUD_LINE), 1))
        painter.setBrush(QColor(theme.HUD_BG))
        painter.drawPath(path)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(theme.TEXT_FAINT))
        cy = t.center().y()
        for dx in (0, 4):
            for dy in (-4, 0, 4):
                painter.drawEllipse(QPointF(t.left() + 11 + dx, cy + dy), 1.1, 1.1)
        painter.setBrush(QColor(theme.ACCENT_BRIGHT))
        painter.drawEllipse(QPointF(t.left() + 29, cy), 3.5, 3.5)
        f = theme.font(11, QFont.DemiBold)
        f.setPixelSize(11)
        f.setLetterSpacing(QFont.AbsoluteSpacing, 0.8)
        painter.setFont(f)
        painter.setPen(QColor(theme.TEXT_DIM))
        painter.drawText(QRectF(t.left() + 38, t.top(), t.width() - 66, t.height()), Qt.AlignVCenter, "PREVIEW (ZOOM LOCKED)")
        painter.drawPixmap(QPointF(t.right() - 22, cy - 7), icons.pixmap("close", theme.TEXT_DIM, 14))
        # border: solid white underneath, black dashes on top = alternating black and white
        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(QColor(255, 255, 255), 2.5, Qt.SolidLine, Qt.FlatCap, Qt.MiterJoin))
        painter.drawRect(r)
        dash = QPen(QColor(0, 0, 0), 2.5, Qt.CustomDashLine, Qt.FlatCap, Qt.MiterJoin)
        dash.setDashPattern([2.4, 2.4])           # in pen widths: 6 px black, 6 px white
        painter.setPen(dash)
        painter.drawRect(r)

    def _draw_label(self, painter, slide=None):
        """The slide's label sticker, as a scanner's label photo would show it (`slide`: another pane's)."""
        r = QRectF(MARGIN, MARGIN, LABEL_SIZE, LABEL_SIZE)
        self._shadow(painter, r, RADIUS)
        self._draw_real_label(painter, r, slide)

    def draw_label_at(self, painter, slide):
        """A pane's label sticker at its top left, at the viewer's label size (registered slides)."""
        def label(p):
            k = self.label_size / LABEL_SIZE
            p.translate(MARGIN, MARGIN)
            p.scale(k, k)
            p.translate(-MARGIN, -MARGIN)
            self._draw_label(p, slide)
        self._blit_cached(painter, ("label", id(slide), round(self.label_size)),
                          QRectF(MARGIN, MARGIN, self.label_size, self.label_size), label)

    def _draw_real_label(self, painter, r, slide=None):
        """The label photo from the slide file, or a plain sticker with the file name when there is none."""
        s = slide or self.slide
        clip = QPainterPath()
        clip.addRoundedRect(r, RADIUS, RADIUS)
        painter.save()
        painter.setClipPath(clip)
        if s.label_image is not None and not s.label_image.isNull():
            painter.fillRect(r, QColor("#f4f4f2"))
            img = s.label_image
            k = min(r.width() / img.width(), r.height() / img.height())
            w, h = img.width() * k, img.height() * k
            painter.setRenderHint(QPainter.SmoothPixmapTransform)
            painter.drawImage(QRectF(r.center().x() - w / 2, r.center().y() - h / 2, w, h), img)
        else:
            painter.fillRect(r, QColor("#e9e9e6"))
            painter.setPen(QColor("#2a2a2a"))
            painter.setFont(theme.font(11, QFont.Bold))
            painter.drawText(r.adjusted(10, 10, -10, -30), Qt.AlignLeft | Qt.AlignTop | Qt.TextWrapAnywhere, s.name)
            painter.setPen(QColor(42, 42, 42, 150))
            painter.setFont(theme.font(9, QFont.Medium))
            painter.drawText(r.adjusted(10, 0, -10, -10), Qt.AlignLeft | Qt.AlignBottom, "No label image")
        painter.restore()
        painter.setPen(QPen(QColor(0, 0, 0, 60), 1))
        painter.setBrush(Qt.NoBrush)
        painter.drawRoundedRect(r, RADIUS, RADIUS)

    @staticmethod
    def empty_text():
        """What to do when no slide is open: a new user's database has none to choose from."""
        def any_in(nodes):
            return any(n["slides"] or any_in(n["children"]) for n in nodes)
        return ("Choose a slide from the database on the left to open it." if any_in(DATABASE) else
                "Click the + next to Slides, on the left, to add your first slides.")

    def _draw_empty(self, painter, vw, vh):
        cx, cy = vw / 2, vh / 2
        # a microscope slide at true proportions: 75 × 25 mm, with a ~20 mm frosted label end
        w, h = 120.0, 40.0
        glass = QRectF(cx - w / 2, cy - 22 - h, w, h)
        frost = QRectF(glass.left(), glass.top(), w * 20 / 75, h)
        clip = QPainterPath()
        clip.addRoundedRect(glass, 3, 3)
        painter.save()
        painter.setClipPath(clip)
        painter.setClipRect(frost, Qt.IntersectClip)
        painter.fillRect(frost, _alpha(theme.TEXT, 22))            # frosted end
        painter.setPen(QPen(_alpha(theme.TEXT, 10), 1))           # faint frosting texture
        for k in range(-int(h), int(frost.width()), 4):
            painter.drawLine(QPointF(frost.left() + k, frost.bottom()), QPointF(frost.left() + k + h, frost.top()))
        painter.restore()
        painter.setPen(QPen(QColor(theme.BORDER_STRONG), 1.5))
        painter.setBrush(Qt.NoBrush)
        painter.drawRoundedRect(glass, 3, 3)
        painter.drawLine(QPointF(frost.right(), glass.top()), QPointF(frost.right(), glass.bottom()))
        painter.setFont(theme.font(14, QFont.DemiBold))
        painter.setPen(QColor(theme.TEXT))
        painter.drawText(QRectF(0, cy + 2, vw, 22), Qt.AlignCenter, "No slide open")
        painter.setFont(theme.font(12))
        painter.setPen(QColor(theme.TEXT_DIM))
        painter.drawText(QRectF(0, cy + 28, vw, 20), Qt.AlignCenter, self.empty_text())

    def _shadow(self, painter, rect, radius):
        painter.setPen(Qt.NoPen)
        for i, a in enumerate((26, 18, 10, 5)):
            painter.setBrush(QColor(0, 0, 0, a))
            painter.drawRoundedRect(rect.adjusted(-i - 1, -i + 1, i + 1, i + 3), radius + i, radius + i)

    def _draw_chip(self, painter, x, y, text, left=True, bottom=False):
        painter.setFont(theme.font(11, QFont.Medium))
        fm = painter.fontMetrics()
        w, h = fm.horizontalAdvance(text) + 20, 24
        rx = x if left else x - w
        ry = y - h if bottom else y
        r = QRectF(rx, ry, w, h)
        self._shadow(painter, r, 6)
        painter.setBrush(QColor(theme.GLASS))
        painter.setPen(QPen(QColor(theme.GLASS_EDGE), 1))
        painter.drawRoundedRect(r, 6, 6)
        painter.setPen(QColor(theme.TEXT))
        painter.drawText(r, Qt.AlignCenter, text)

    def _floating_panel(self, painter, rect):
        """Shared look for every floating element: dark glass, hairline edge, soft shadow."""
        self._shadow(painter, rect, RADIUS)
        painter.setPen(QPen(QColor(theme.GLASS_EDGE), 1))
        painter.setBrush(QColor(theme.GLASS))
        painter.drawRoundedRect(rect, RADIUS, RADIUS)

    def _draw_scalebar(self, painter, vh, mpp=False, scale=None):
        """The scale bar at the bottom left (`mpp`, `scale`: another pane's µm per slide px and screen px per slide
        px; this view's by default)."""
        if mpp is False:
            mpp, scale = self.um_per_px(), self.transform().m11()
        um_per_screen_px = (mpp or 1.0) / (scale or 1)     # no pixel size: the bar counts pixels
        length_um = 10
        for cand in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000):
            if cand / um_per_screen_px >= 70:
                length_um = cand
                break
        px = round(length_um / um_per_screen_px * 2) / 2              # half pixels: fewer cached versions
        bg = QRectF(MARGIN, vh - MARGIN - SCALEBAR_H, px + 28, SCALEBAR_H)
        label = (f"{length_um:,} px" if mpp is None else
                 f"{length_um} µm" if length_um < 1000 else f"{length_um / 1000:g} mm")

        def bar(p):
            self._floating_panel(p, bg)
            x = bg.left() + 14
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(theme.TEXT))
            p.drawRoundedRect(QRectF(x, bg.bottom() - 12, px, 3), 1.5, 1.5)
            p.setFont(theme.font(11, QFont.Medium))
            p.setPen(QColor(theme.TEXT))
            p.drawText(QRectF(x, bg.top() + 5, px, 18), Qt.AlignCenter, label)
        self._blit_cached(painter, ("scale", label, px), bg, bar)

    def _draw_minimap(self, painter, vw):
        r = self.overview_rect()
        frame = self._overview_frame()
        clip = QPainterPath()
        clip.addRoundedRect(r, RADIUS - 4 - OVERVIEW_PAD, RADIUS - 4 - OVERVIEW_PAD)

        def base(p):
            # thin, dark border: a near-black rim with a faint hairline, plus the shared soft shadow
            self._shadow(p, frame, RADIUS - 4)
            p.setPen(QPen(QColor(theme.GLASS_EDGE), 1))
            p.setBrush(QColor(theme.HUD_BG))
            p.drawRoundedRect(frame, RADIUS - 4, RADIUS - 4)
            p.setClipPath(clip)
            p.drawPixmap(r.topLeft(), self._overview_pixmap())
        icc = self.tile_item.icc and self.slide.has_icc()
        lv = self.tile_item.levels
        self._blit_cached(painter, ("overview", id(self.slide), icc, lv.key() if lv is not None else None), frame, base)
        painter.save()
        painter.setClipPath(clip)
        vis = self.mapToScene(self.viewport().rect()).boundingRect()
        reg = self._overview_region()
        if not vis.contains(reg):
            s = r.width() / reg.width()
            vr = QRectF(r.x() + (vis.x() - reg.x()) * s, r.y() + (vis.y() - reg.y()) * s, vis.width() * s, vis.height() * s)
            painter.setPen(QPen(QColor(theme.ACCENT_BRIGHT), 1.5))
            tint = QColor(theme.ACCENT_BRIGHT)
            tint.setAlpha(36)
            painter.setBrush(tint)
            painter.drawRect(vr.intersected(r))
        if self._drag and self._drag[0] == "ovzoom":   # region being drawn for zoom to region
            pen = QPen(QColor(255, 255, 255, 235), 1.25, Qt.DashLine)
            pen.setDashPattern([4, 3])
            painter.setPen(pen)
            painter.setBrush(QColor(255, 255, 255, 30))
            painter.drawRect(QRectF(self._drag[1], self._drag[2]).normalized())
        painter.restore()
        if self._mm_hover or (self._drag and self._drag[0] == "resize"):
            # resize grip: two faint diagonal strokes, shown only while the pointer is on the overview
            g = QRectF(frame.left(), frame.bottom() - 20, 20, 20)
            for col, w in ((QColor(0, 0, 0, 140), 3.0), (QColor(255, 255, 255, 200), 1.2)):
                pen = QPen(col, w)
                pen.setCapStyle(Qt.RoundCap)
                painter.setPen(pen)
                for d in (6, 11):
                    painter.drawLine(QPointF(g.left() + 5, g.bottom() - 5 - d), QPointF(g.left() + 5 + d, g.bottom() - 5))
