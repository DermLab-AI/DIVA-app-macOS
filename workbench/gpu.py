"""The slide drawn on the GPU (Direct3D 11 on Windows, through Qt's QRhi).

GpuSlideLayer sits under the viewer's see-through QGraphicsView, which keeps doing everything else:
mouse handling, annotations, the overview, scale bar and label. Only the slide's tiles are drawn here.

Why: drawing tiles with QPainter keeps the interface thread busy (about 8 ms a frame at 1440p on the
laptop DIVA is developed on, more with placeholders) and its frames aren't paced to the screen. Here
each tile is uploaded once as a texture and then only moved, about 1 ms a frame, one frame per screen
refresh. Shared tile edges are drawn exactly once (the GPU's rasterization rules), so there are no
gaps at fractional display scaling, and zoomed-out tiles use mipmaps (no shimmer) while zoomed-in
pixels stay crisp squares (nearest sampling when enlarging).

Layers, coarse first (as in the Iris pathology viewer): the thumbnail, then the sharpest coarser
pyramid level that is complete for the view, then any sharper tiles that are ready. A tile that isn't
ready is simply not drawn, so the coarser layer shows through; when it arrives it shows at once
(FADE_MS can make it fade in instead).

If the GPU path can't start, the layer reports `failed` and the viewer keeps drawing on the CPU.
"""
import atexit
import ctypes
import os
import sys
import time
import traceback
import weakref
from collections import OrderedDict
from pathlib import Path

import numpy as np
from PySide6.QtCore import QFile, QIODevice, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (QColor, QImage, QTransform, QRhiBuffer, QRhiDepthStencilClearValue, QRhiGraphicsPipeline,
                           QRhiSampler, QRhiShaderResourceBinding, QRhiShaderStage, QRhiTexture,
                           QRhiVertexInputAttribute, QRhiVertexInputBinding, QRhiVertexInputLayout,
                           QRhiViewport, QShader)
from PySide6.QtWidgets import QApplication, QRhiWidget

from . import linked, slides as wsi, theme

SHADERS = Path(__file__).resolve().parent / "assets" / "shaders"


def enabled():
    """GPU drawing unless turned off with the environment variable DIVA_GPU=0."""
    return os.environ.get("DIVA_GPU", "1").strip() != "0"


# ---------------------------------------------------------------- which GPU
from .startup import choose_adapter  # noqa: E402,F401  (lives there so it runs before the heavy imports)


def _upright(x0, y0, x1, y1):
    """An upright rectangle's corners: top left, top right, bottom left, bottom right."""
    return (x0, y0, x1, y0, x0, y1, x1, y1)


def dot_radius_px(radius_um, min_diameter_um, mpp, px_per_slide_px):
    """A cell dot's radius on screen (px): `radius_um` on the slide, kept between 1.5 and 6.75 px, but never
    less than `min_diameter_um` across on the slide (so zoomed far in it grows with the tissue)."""
    raw = radius_um / mpp * px_per_slide_px
    return max(min(max(raw, 1.5), 6.75), min_diameter_um / 2 / mpp * px_per_slide_px)


def _shader(name):
    f = QFile(str(SHADERS / name))
    if not f.open(QIODevice.OpenModeFlag.ReadOnly):
        raise RuntimeError(f"missing shader {name}")
    return QShader.fromSerialized(f.readAll())


# ---------------------------------------------------------------- the layer
class GpuSlideLayer(QRhiWidget):
    """The slide's tiles, drawn on the GPU under the viewer (see the module docstring)."""
    ready = Signal()                # the first frame was drawn: the viewer can stop drawing tiles itself
    failed = Signal(str)            # the GPU path doesn't work here: the viewer keeps drawing on the CPU

    BUDGET = 320 * 2 ** 20          # GPU memory for tile textures (a 512 px tile with mipmaps: ~1.4 MB)
    UPLOAD_SHARE = 0.5              # per frame, new textures are made for up to this share of the screen's
                                    # refresh interval (17 ms at 29 Hz, 8 ms at 60 Hz); the rest next frame
    UPLOADS_MIN, UPLOADS_MAX = 4, 96   # ... but at least / at most this many (about 0.3 ms each on the
                                       # development laptop, so a 150-tile view needs ~5 frames, not 13)
    FADE_MS = 0                     # a sharp tile that arrives over its placeholder fades in this long;
                                    # 0: it shows at once (chosen: the fade cost ~3 frames at 29 Hz)
    STRIDE = 5                      # floats per vertex: x, y (clip space), u, v, opacity

    def __init__(self, viewer):
        super().__init__(viewer)    # created inside its window: PySide only calls render() then
        self.viewer = viewer
        self.ok = None              # None: not started yet; True: drawing; False: failed
        self.error = None
        self.device = ""
        self._rhi = None
        self._ps = None
        self._vbuf = None
        self._vcap = 0
        self._tex = OrderedDict()   # key -> [texture, bindings, bytes, last frame used]
        self._bytes = 0
        self._first = {}            # sharp tile key -> when it was first drawn (its fade)
        # cells (see "cells" below): one dot per cell, drawn over the slide in one call; zoomed out, a
        # picture of counts instead; selected cells get a white disc under their dot
        self._cells = None          # float32 array (n, 4): x, y (slide px), class, probability (-1: hidden)
        self._cells_dirty = False   # the whole array must be sent again
        self._cell_ranges = []      # (first row, end row) to send again (edits)
        self._sel = None            # float32 (k, 4): the selected cells, same layout
        self._sel_dirty = False
        self._pic = None            # the zoomed-out pictures of counts: [(h, w, 4) uint8 premultiplied, slide px
                                    # per square], finest first (cells.CellSet.count_levels)
        self._pic_dirty = False
        self._cell_res = None       # GPU objects for cells (see _cell_pipeline)
        self.cells_visible = True
        self.cell_fill = True       # cells as filled discs (else rings)
        self.cell_colors = [(0.95, 0.30, 0.30, 1.0), (0.30, 0.65, 0.98, 1.0), (0.35, 0.85, 0.45, 1.0),
                            (1.0, 1.0, 1.0, 1.0)]
        self.cell_threshold = 0.0   # cells below this probability aren't drawn
        self.cell_radius_um = 4.0   # dot radius on the slide (kept between 1.5 and 6.75 screen px) ...
        self.cell_min_diameter_um = 2.25  # ... but never less than this across, on the slide
        self.cell_mode = ""         # last frame: "dots", "picture", "both" (cross-fading) or "" (none)
        self.cell_rows_sent = 0     # cell rows sent to the GPU so far (tests: edits send only what changed)
        # annotations (see "annotations" below): every shown layer's fill (triangles) and outline (segments),
        # drawn over the slide in two calls, in the same frame as the tiles
        self._anno = None           # (fill vertices float32 (n, 6), outline segments float32 (m, 8)) or None
        self._anno_dirty = False
        self._anno_res = None       # GPU objects for annotations (see _anno_pipeline)
        self.annotations_visible = True
        self.anno_fill = True       # shading inside the shapes (else outlines only)
        self.anno_line_px = 1.6     # outline width in interface points (times the screen scaling)
        self.picture_shown = None   # last picture level drawn
        # an analysis result over the slide (the PCA feature map): one RGBA picture, drawn between the
        # slide and the annotations at its own opacity
        self._result = None         # ((h, w, 4) uint8 premultiplied, slide px per picture px) or None
        self._result_dirty = False
        self._result_res = None
        self.result_visible = False
        self.result_opacity = 0.7
        self._rpts = None           # a nucleus run's nuclei: float32 (n, 4) like cells (class 0), drawn as dots
        self._rpts_dirty = False    # with the result (its button and opacity) in `rpts_color`
        self.rpts_palette = []
        self.rpts_color = (0.31, 0.76, 0.78, 1.0)
        self._frame = 0
        self.stats = {}
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        # release GPU resources before Qt tears the device down: on quit, and (last resort, e.g. a
        # script exiting with the window still open) when Python exits
        app = QApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self.shutdown)
        ref = weakref.ref(self)
        atexit.register(lambda: ref() is not None and ref().shutdown())

    # ---- set-up
    def initialize(self, cb):
        try:
            self._initialize(cb)
        except Exception as e:
            self._fail(f"{type(e).__name__}: {e}")

    def _initialize(self, cb):
        rhi = self.rhi()
        if rhi is None:
            raise RuntimeError("no GPU device")
        if rhi is self._rhi and self._ps is not None:
            return                                   # only the size changed
        self._drop_all()
        self._rhi = rhi
        info = rhi.driverInfo()                      # keep the struct alive while reading it
        self.device = f"{rhi.backendName()}, {bytes(info.deviceName).decode(errors='replace')}"
        self._sampler = rhi.newSampler(QRhiSampler.Filter.Nearest,      # enlarging: crisp pixels
                                       QRhiSampler.Filter.Linear,       # shrinking: smooth ...
                                       QRhiSampler.Filter.Linear,       # ... between mipmaps too
                                       QRhiSampler.AddressMode.ClampToEdge, QRhiSampler.AddressMode.ClampToEdge)
        self._sampler.create()
        # a bindings object shaped like every tile's, for the pipeline (never drawn, so no upload)
        blank = rhi.newTexture(QRhiTexture.Format.BGRA8, QSize(1, 1), 1)
        blank.create()
        blank_srb = rhi.newShaderResourceBindings()
        blank_srb.setBindings([QRhiShaderResourceBinding.sampledTexture(
            1, QRhiShaderResourceBinding.StageFlag.FragmentStage, blank, self._sampler)])
        blank_srb.create()
        self._blank = (blank, blank_srb)
        # display levels (tile.frag): one small uniform buffer shared by every tile, sent each frame
        self._lv_buf = rhi.newBuffer(QRhiBuffer.Type.Dynamic, QRhiBuffer.UsageFlag.UniformBuffer, 48)
        self._lv_buf.create()
        tile_srb = rhi.newShaderResourceBindings()
        tile_srb.setBindings(self._tile_bindings(blank))
        tile_srb.create()
        self._blank_tile = tile_srb
        ps = rhi.newGraphicsPipeline()
        ps.setShaderStages([QRhiShaderStage(QRhiShaderStage.Type.Vertex, _shader("tile.vert.qsb")),
                            QRhiShaderStage(QRhiShaderStage.Type.Fragment, _shader("tile.frag.qsb"))])
        layout = QRhiVertexInputLayout()
        layout.setBindings([QRhiVertexInputBinding(self.STRIDE * 4)])
        layout.setAttributes([QRhiVertexInputAttribute(0, 0, QRhiVertexInputAttribute.Format.Float2, 0),
                              QRhiVertexInputAttribute(0, 1, QRhiVertexInputAttribute.Format.Float2, 8),
                              QRhiVertexInputAttribute(0, 2, QRhiVertexInputAttribute.Format.Float, 16)])
        ps.setVertexInputLayout(layout)
        blend = QRhiGraphicsPipeline.TargetBlend()
        blend.enable = True
        blend.srcColor = blend.srcAlpha = QRhiGraphicsPipeline.BlendFactor.One
        blend.dstColor = blend.dstAlpha = QRhiGraphicsPipeline.BlendFactor.OneMinusSrcAlpha
        ps.setTargetBlends([blend])
        ps.setShaderResourceBindings(self._blank_tile)
        ps.setRenderPassDescriptor(self.renderTarget().renderPassDescriptor())
        if not ps.create():
            raise RuntimeError("couldn't create the drawing pipeline")
        self._ps = ps
        self._yup = rhi.isYUpInNDC()
        self._pending_batch = None

    # ---- annotations
    def set_annotations(self, fills=None, lines=None):
        """The annotation layers to draw (annomesh.MeshCache.build): fill triangles and outline segments in
        slide pixels, with their colors; None for none. Sent to the GPU when they change (an edit); panning
        and zooming then only change the view numbers."""
        empty = (fills is None or not len(fills)) and (lines is None or not len(lines))
        self._anno = None if empty else (fills, lines)
        self._anno_dirty = True
        self.update()

    def _anno_pipeline(self):
        rhi = self._rhi
        ubuf = rhi.newBuffer(QRhiBuffer.Type.Dynamic, QRhiBuffer.UsageFlag.UniformBuffer, 32)
        ubuf.create()
        srb = rhi.newShaderResourceBindings()
        srb.setBindings([QRhiShaderResourceBinding.uniformBuffer(
            0, QRhiShaderResourceBinding.StageFlag.VertexStage | QRhiShaderResourceBinding.StageFlag.FragmentStage,
            ubuf)])
        srb.create()
        blend = QRhiGraphicsPipeline.TargetBlend()
        blend.enable = True
        blend.srcColor = blend.srcAlpha = QRhiGraphicsPipeline.BlendFactor.One
        blend.dstColor = blend.dstAlpha = QRhiGraphicsPipeline.BlendFactor.OneMinusSrcAlpha

        def pipeline(vert, frag, bindings, attributes):
            ps = rhi.newGraphicsPipeline()
            ps.setShaderStages([QRhiShaderStage(QRhiShaderStage.Type.Vertex, _shader(vert)),
                                QRhiShaderStage(QRhiShaderStage.Type.Fragment, _shader(frag))])
            layout = QRhiVertexInputLayout()
            layout.setBindings(bindings)
            layout.setAttributes(attributes)
            ps.setVertexInputLayout(layout)
            ps.setTargetBlends([blend])
            ps.setShaderResourceBindings(srb)
            ps.setRenderPassDescriptor(self.renderTarget().renderPassDescriptor())
            if not ps.create():
                raise RuntimeError(f"couldn't create the annotation pipeline ({vert})")
            return ps

        A = QRhiVertexInputAttribute
        fill = pipeline("anno_fill.vert.qsb", "anno_fill.frag.qsb", [QRhiVertexInputBinding(24)],
                        [A(0, 0, A.Format.Float2, 0), A(0, 1, A.Format.Float4, 8)])
        line = pipeline("anno_line.vert.qsb", "anno_line.frag.qsb",
                        [QRhiVertexInputBinding(8),
                         QRhiVertexInputBinding(32, QRhiVertexInputBinding.Classification.PerInstance)],
                        [A(0, 0, A.Format.Float2, 0), A(1, 1, A.Format.Float4, 0), A(1, 2, A.Format.Float4, 16)])
        corners = np.array([0, -1, 1, -1, 0, 1, 0, 1, 1, -1, 1, 1], np.float32)       # (end, side) x 6
        qbuf = rhi.newBuffer(QRhiBuffer.Type.Immutable, QRhiBuffer.UsageFlag.VertexBuffer, corners.nbytes)
        qbuf.create()
        self._anno_res = {"fill": fill, "line": line, "srb": srb, "ubuf": ubuf, "quad": qbuf,
                          "quad_data": corners, "fills": None, "lines": None, "fcap": 0, "lcap": 0, "sent_quad": False}
        self._anno_dirty = True

    def _prepare_annos(self, batch, w, h):
        """Before the pass: send changed annotations and this frame's numbers. Returns (fill vertices,
        outline segments) to draw."""
        if not self.annotations_visible or self._anno is None:
            return 0, 0
        if self._anno_res is None:
            self._anno_pipeline()
        res = self._anno_res
        if not res["sent_quad"]:
            batch.uploadStaticBuffer(res["quad"], res["quad_data"].tobytes())
            res["sent_quad"] = True
        fills, lines = self._anno
        if self._anno_dirty:
            for arr, key, cap in ((fills, "fills", "fcap"), (lines, "lines", "lcap")):
                if arr is not None and len(arr):
                    data = arr.tobytes()
                    batch.uploadStaticBuffer(self._buffer(res, key, cap, data), 0, len(data), data)
            self._anno_dirty = False
        m, dx, dy = self._view_numbers(w, h)
        sy = -1.0 if self._yup else 1.0
        dpr = w / max(1, self.viewer.viewport().width())
        hw = self.anno_line_px * dpr / 2 + 0.5                  # half the outline, plus a pixel to fade
        u = np.array([2 * m / w, sy * 2 * m / h, 2 * dx / w - 1, sy * (2 * dy / h - 1),
                      2 / w, sy * 2 / h, hw, 0.0], np.float32)
        batch.updateDynamicBuffer(res["ubuf"], 0, u.nbytes, u.tobytes())
        return (len(fills) if fills is not None else 0), (len(lines) if lines is not None else 0)

    def _draw_annos(self, cb, w, h, n_fill, n_line):
        res = self._anno_res
        if n_fill:
            cb.setGraphicsPipeline(res["fill"])
            cb.setViewport(self._vp)
            cb.setShaderResources(res["srb"])
            cb.setVertexInput(0, [(res["fills"], 0)])
            cb.draw(n_fill)
        if n_line:
            cb.setGraphicsPipeline(res["line"])
            cb.setViewport(self._vp)
            cb.setShaderResources(res["srb"])
            cb.setVertexInput(0, [(res["quad"], 0), (res["lines"], 0)])
            cb.draw(6, n_line)

    def _drop_annos(self):
        res, self._anno_res = self._anno_res, None
        if res is None:
            return
        for k in ("fill", "line", "srb", "ubuf", "quad", "fills", "lines"):
            if res[k] is not None:
                res[k].destroy()

    # ---- cells
    DOTS_FROM, DOTS_FULL = 0.6, 1.2   # dot radius (device px, before clamping) where dots start to show over
                                      # the zoomed-out picture, and where the picture is gone
    PIC_SQUARE_PX = 3.0               # the picture level shown: the finest whose squares are this big on screen
    SEL_COLOR = (1.0, 1.0, 1.0, 1.0)
    CLASSES = 256                     # dots.vert's colors: 254 classes, a spare, unassigned

    def set_cells(self, x=None, y=None, cls=None, prob=None):
        """Cells from separate columns (None: none); see set_cell_rows."""
        if x is None or len(x) == 0:
            self.set_cell_rows(None)
            return
        a = np.empty((len(x), 4), np.float32)
        a[:, 0], a[:, 1], a[:, 2], a[:, 3] = x, y, cls, prob
        self.set_cell_rows(a)

    def set_cell_rows(self, rows, same_up_to=None):
        """Cells to draw as dots over the slide: float32 (n, 4) x, y (slide px), class, probability (a
        negative probability hides a cell); None for none. Kept by reference and sent to the GPU once;
        panning, zooming, the threshold and the class colors then only change a few numbers per frame.
        `same_up_to`: the first rows are what the GPU already has (cells were added or taken off the end):
        only the rest is sent, while the GPU buffer is big enough."""
        old = self._cells
        self._cells = None if rows is None or len(rows) == 0 else rows
        if same_up_to is not None and old is not None and self._cells is not None and not self._cells_dirty:
            if len(self._cells) > same_up_to:
                self._cell_ranges.append((int(same_up_to), len(self._cells)))
        else:
            self._cells_dirty = True
            self._cell_ranges = []
        self.update()

    def update_cell_rows(self, lo, hi):
        """Rows lo..hi of the array given to set_cell_rows changed (an edit): send just those again."""
        if self._cells is not None and hi > lo:
            self._cell_ranges.append((int(lo), int(hi)))
            self.update()

    def set_cell_selection(self, rows):
        """The selected cells (float32 (k, 4), as set_cell_rows), drawn with a white disc around them."""
        self._sel = None if rows is None or len(rows) == 0 else np.ascontiguousarray(rows, np.float32)
        self._sel_dirty = True
        self.update()

    def set_cell_picture(self, levels):
        """The zoomed-out pictures of cells ([(h, w, 4) uint8 premultiplied RGBA, slide px per square], finest
        first), shown instead of dots when they would be too small to see; None for none. Each level is sent
        to the GPU when it is first shown after a change."""
        self._pic = None if not levels else [(np.ascontiguousarray(img), float(g)) for img, g in levels]
        self._pic_dirty = True
        self.update()

    # ---- an analysis result over the slide
    def set_result(self, img=None, px=1.0, origin=(0, 0)):
        """The result picture ((h, w, 4) uint8 premultiplied RGBA, `px` slide px per picture px, from the
        slide's top-left corner), or None."""
        self._result = None if img is None else (np.ascontiguousarray(img), float(px), origin)
        self._result_dirty = True
        self.update()

    def set_result_points(self, rows=None, color=None, palette=None):
        """A nucleus run's nuclei shown as dots with the analysis result (float32 (n, 4): x, y, 0, 1), or None."""
        self._rpts = None if rows is None or len(rows) == 0 else np.ascontiguousarray(rows, np.float32)
        if color is not None:
            self.rpts_color = tuple(color)
        self.rpts_palette = list(palette or [])
        self._rpts_dirty = True
        self.update()

    def _prepare_rpoints(self, batch, w, h):
        """Before the pass: a nucleus result's dots (sent when they changed) and this frame's numbers. Returns how
        many to draw."""
        if self._rpts is None or not self.result_visible:
            return 0
        if self._cell_res is None:
            self._cell_pipeline()
            batch.uploadStaticBuffer(self._cell_res["quad"], self._cell_res["quad_data"].tobytes())
        res = self._cell_res
        if self._rpts_dirty or res["rpbuf"] is None:
            data = self._rpts.tobytes()
            batch.uploadStaticBuffer(self._buffer(res, "rpbuf", "rpcap", data), 0, len(data), data)
            self._rpts_dirty = False
        m, dx, dy = self._view_numbers(w, h)
        mpp = getattr(self.viewer.slide, "mpp", None) or 0.25
        r = dot_radius_px(self.cell_radius_um * 0.75, self.cell_min_diameter_um, mpp, m)
        sy = -1.0 if self._yup else 1.0
        view = [2 * m / w, sy * 2 * m / h, 2 * dx / w - 1, sy * (2 * dy / h - 1)]
        a = float(self.result_opacity)
        colors = (self.rpts_palette + [self.rpts_color] * self.CLASSES)[:self.CLASSES]
        table = [v for col in colors for v in (*[c * a for c in col[:3]], a)]
        u = np.array(view + [2 * r / w, 2 * r / h, -10.0, -1.0] + table, np.float32)
        batch.updateDynamicBuffer(res["rp"][1], 0, u.nbytes, u.tobytes())
        return len(self._rpts)

    def _prepare_result(self, batch, w, h, quads):
        """Send a new result picture; add its quad. Returns the quad index or None."""
        if self._result_res is None and (self._result is None or not self.result_visible):
            return None
        rhi = self._rhi
        if self._result_res is None:
            # like slide tiles: crisp squares when enlarged (each square is one backbone token), smooth when shrunk
            sampler = rhi.newSampler(QRhiSampler.Filter.Nearest, QRhiSampler.Filter.Linear, QRhiSampler.Filter.Linear,
                                     QRhiSampler.AddressMode.ClampToEdge, QRhiSampler.AddressMode.ClampToEdge)
            sampler.create()
            ps = rhi.newGraphicsPipeline()
            ps.setShaderStages([QRhiShaderStage(QRhiShaderStage.Type.Vertex, _shader("tile.vert.qsb")),
                                QRhiShaderStage(QRhiShaderStage.Type.Fragment, _shader("overlay.frag.qsb"))])
            layout = QRhiVertexInputLayout()
            layout.setBindings([QRhiVertexInputBinding(self.STRIDE * 4)])
            layout.setAttributes([QRhiVertexInputAttribute(0, 0, QRhiVertexInputAttribute.Format.Float2, 0),
                                  QRhiVertexInputAttribute(0, 1, QRhiVertexInputAttribute.Format.Float2, 8),
                                  QRhiVertexInputAttribute(0, 2, QRhiVertexInputAttribute.Format.Float, 16)])
            ps.setVertexInputLayout(layout)
            blend = QRhiGraphicsPipeline.TargetBlend()
            blend.enable = True
            blend.srcColor = blend.srcAlpha = QRhiGraphicsPipeline.BlendFactor.One
            blend.dstColor = blend.dstAlpha = QRhiGraphicsPipeline.BlendFactor.OneMinusSrcAlpha
            ps.setTargetBlends([blend])
            ps.setShaderResourceBindings(self._blank[1])
            ps.setRenderPassDescriptor(self.renderTarget().renderPassDescriptor())
            if not ps.create():
                raise RuntimeError("couldn't create the result pipeline")
            self._result_res = {"ps": ps, "sampler": sampler, "tex": None, "srb": None}
            self._result_dirty = True
        res = self._result_res
        if self._result_dirty:
            if res["tex"] is not None:
                res["srb"].destroy()
                res["tex"].destroy()
                res["tex"] = res["srb"] = None
            if self._result is not None:
                img = self._result[0]
                qi = QImage(img.data, img.shape[1], img.shape[0], img.shape[1] * 4,
                            QImage.Format_RGBA8888_Premultiplied).copy()
                tex = rhi.newTexture(QRhiTexture.Format.RGBA8, QSize(qi.width(), qi.height()), 1,
                                     QRhiTexture.Flag.MipMapped | QRhiTexture.Flag.UsedWithGenerateMips)
                tex.create()
                batch.uploadTexture(tex, qi)
                batch.generateMips(tex)
                srb = rhi.newShaderResourceBindings()
                srb.setBindings([QRhiShaderResourceBinding.sampledTexture(
                    1, QRhiShaderResourceBinding.StageFlag.FragmentStage, tex, res["sampler"])])
                srb.create()
                res["tex"], res["srb"] = tex, srb
            self._result_dirty = False
        if res["srb"] is None or not self.result_visible or self._result is None:
            return None
        img, px, (x0, y0) = self._result
        m, dx, dy = self._view_numbers(w, h)
        dx, dy = dx + x0 * m, dy + y0 * m
        quads.append((res["srb"], _upright(dx, dy, img.shape[1] * px * m + dx, img.shape[0] * px * m + dy),
                      float(self.result_opacity), w, h))
        return len(quads) - 1

    def _drop_result(self):
        res, self._result_res = self._result_res, None
        if res is None:
            return
        for k in ("srb", "tex", "ps", "sampler"):
            if res[k] is not None:
                res[k].destroy()

    def _cell_pipeline(self):
        """GPU objects for cells: the dot pipeline and its two sets of uniforms (dots, selection), the
        shared quad, the cell and selection buffers, and the picture's pipeline, sampler and texture."""
        rhi = self._rhi
        quad = np.array([-1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1], np.float32)
        qbuf = rhi.newBuffer(QRhiBuffer.Type.Immutable, QRhiBuffer.UsageFlag.VertexBuffer, quad.nbytes)
        qbuf.create()

        def bindings():
            ubuf = rhi.newBuffer(QRhiBuffer.Type.Dynamic, QRhiBuffer.UsageFlag.UniformBuffer, 32 + 16 * self.CLASSES)
            ubuf.create()
            srb = rhi.newShaderResourceBindings()
            srb.setBindings([QRhiShaderResourceBinding.uniformBuffer(
                0, QRhiShaderResourceBinding.StageFlag.VertexStage, ubuf)])
            srb.create()
            return srb, ubuf

        dots, sel, rp = bindings(), bindings(), bindings()
        ps = rhi.newGraphicsPipeline()
        ps.setShaderStages([QRhiShaderStage(QRhiShaderStage.Type.Vertex, _shader("dots.vert.qsb")),
                            QRhiShaderStage(QRhiShaderStage.Type.Fragment, _shader("dots.frag.qsb"))])
        layout = QRhiVertexInputLayout()
        layout.setBindings([QRhiVertexInputBinding(8),
                            QRhiVertexInputBinding(16, QRhiVertexInputBinding.Classification.PerInstance)])
        layout.setAttributes([QRhiVertexInputAttribute(0, 0, QRhiVertexInputAttribute.Format.Float2, 0),
                              QRhiVertexInputAttribute(1, 1, QRhiVertexInputAttribute.Format.Float2, 0),
                              QRhiVertexInputAttribute(1, 2, QRhiVertexInputAttribute.Format.Float2, 8)])
        ps.setVertexInputLayout(layout)
        blend = QRhiGraphicsPipeline.TargetBlend()
        blend.enable = True
        blend.srcColor = blend.srcAlpha = QRhiGraphicsPipeline.BlendFactor.One
        blend.dstColor = blend.dstAlpha = QRhiGraphicsPipeline.BlendFactor.OneMinusSrcAlpha
        ps.setTargetBlends([blend])
        ps.setShaderResourceBindings(dots[0])
        ps.setRenderPassDescriptor(self.renderTarget().renderPassDescriptor())
        if not ps.create():
            raise RuntimeError("couldn't create the cell pipeline")
        # the picture: drawn like a tile (same vertices), with its own transparency, smooth when shrunk
        sampler = rhi.newSampler(QRhiSampler.Filter.Linear, QRhiSampler.Filter.Linear, QRhiSampler.Filter.Linear,
                                 QRhiSampler.AddressMode.ClampToEdge, QRhiSampler.AddressMode.ClampToEdge)
        sampler.create()
        pps = rhi.newGraphicsPipeline()
        pps.setShaderStages([QRhiShaderStage(QRhiShaderStage.Type.Vertex, _shader("tile.vert.qsb")),
                             QRhiShaderStage(QRhiShaderStage.Type.Fragment, _shader("overlay.frag.qsb"))])
        playout = QRhiVertexInputLayout()
        playout.setBindings([QRhiVertexInputBinding(self.STRIDE * 4)])
        playout.setAttributes([QRhiVertexInputAttribute(0, 0, QRhiVertexInputAttribute.Format.Float2, 0),
                               QRhiVertexInputAttribute(0, 1, QRhiVertexInputAttribute.Format.Float2, 8),
                               QRhiVertexInputAttribute(0, 2, QRhiVertexInputAttribute.Format.Float, 16)])
        pps.setVertexInputLayout(playout)
        pps.setTargetBlends([blend])
        pps.setShaderResourceBindings(self._blank[1])
        pps.setRenderPassDescriptor(self.renderTarget().renderPassDescriptor())
        if not pps.create():
            raise RuntimeError("couldn't create the cell picture pipeline")
        self._cell_res = {"ps": ps, "quad": qbuf, "quad_data": quad, "dots": dots, "sel": sel, "cells": None,
                          "selbuf": None, "pps": pps, "sampler": sampler, "pic": {}, "cap": 0, "selcap": 0,
                          "rp": rp, "rpbuf": None, "rpcap": 0}
        self._cells_dirty = self._sel_dirty = self._pic_dirty = self._rpts_dirty = True

    def _buffer(self, res, key, cap_key, data):
        """An instance buffer big enough for `data` (made again if too small)."""
        if res[key] is None or res[cap_key] < len(data):
            if res[key] is not None:
                res[key].destroy()
            res[cap_key] = max(len(data) + len(data) // 4, 1024)    # room for cells added by hand
            res[key] = self._rhi.newBuffer(QRhiBuffer.Type.Immutable, QRhiBuffer.UsageFlag.VertexBuffer, res[cap_key])
            res[key].create()
        return res[key]

    def _view_numbers(self, w, h):
        """Slide px -> device px for this frame: (scale, dx, dy)."""
        v = self.viewer
        tr = v.viewportTransform()
        dpr = w / max(1, v.viewport().width())
        return tr.m11() * dpr, tr.dx() * dpr, tr.dy() * dpr

    def _prepare_cells(self, batch, w, h, quads):
        """Before the pass: send what changed (cells, edited rows, selection, picture) and this frame's
        numbers; add the picture's quad to `quads`. Returns (dots to draw, selected to draw, picture quad
        index or None)."""
        if not self.cells_visible or (self._cells is None and self._pic is None):
            self.cell_mode = ""
            return 0, 0, None
        if self._cell_res is None:
            self._cell_pipeline()
            batch.uploadStaticBuffer(self._cell_res["quad"], self._cell_res["quad_data"].tobytes())
        res = self._cell_res
        if self._cells is not None and (self._cells_dirty or res["cells"] is None or res["cap"] < self._cells.nbytes):
            data = self._cells.tobytes()
            batch.uploadStaticBuffer(self._buffer(res, "cells", "cap", data), 0, len(data), data)
            self._cells_dirty, self._cell_ranges = False, []
            self.cell_rows_sent += len(self._cells)
        elif self._cell_ranges and self._cells is not None:
            lo = min(r[0] for r in self._cell_ranges)
            hi = min(len(self._cells), max(r[1] for r in self._cell_ranges))
            if hi > lo:
                part = self._cells[lo:hi].tobytes()
                batch.uploadStaticBuffer(res["cells"], lo * 16, len(part), part)
                self.cell_rows_sent += hi - lo
            self._cell_ranges = []
        if self._sel_dirty:
            if self._sel is not None:
                data = self._sel.tobytes()
                batch.uploadStaticBuffer(self._buffer(res, "selbuf", "selcap", data), 0, len(data), data)
            self._sel_dirty = False
        if self._pic_dirty:                           # a new or edited picture: levels are sent again when shown
            for tex, srb in res["pic"].values():
                srb.destroy()
                tex.destroy()
            res["pic"] = {}
            self._pic_dirty = False
        m, dx, dy = self._view_numbers(w, h)
        mpp = getattr(self.viewer.slide, "mpp", None) or 0.25
        raw = self.cell_radius_um / mpp * m                      # the dot radius the zoom asks for
        fade = 1.0 if self._pic is None else float(np.clip((raw - self.DOTS_FROM) / (self.DOTS_FULL - self.DOTS_FROM), 0, 1))
        pic_i = None
        if self._pic is not None and fade < 1.0:
            lv = self.picture_level(m)
            img, g = self._pic[lv]
            if lv not in res["pic"]:
                qi = QImage(img.data, img.shape[1], img.shape[0], img.shape[1] * 4,
                            QImage.Format_RGBA8888_Premultiplied).copy()
                tex = self._rhi.newTexture(QRhiTexture.Format.RGBA8, QSize(qi.width(), qi.height()), 1,
                                           QRhiTexture.Flag.MipMapped | QRhiTexture.Flag.UsedWithGenerateMips)
                tex.create()
                batch.uploadTexture(tex, qi)
                batch.generateMips(tex)
                srb = self._rhi.newShaderResourceBindings()
                srb.setBindings([QRhiShaderResourceBinding.sampledTexture(
                    1, QRhiShaderResourceBinding.StageFlag.FragmentStage, tex, res["sampler"])])
                srb.create()
                res["pic"][lv] = (tex, srb)
            pic_i = len(quads)
            self.picture_shown = lv
            quads.append((res["pic"][lv][1], _upright(dx, dy, img.shape[1] * g * m + dx, img.shape[0] * g * m + dy),
                          1.0 - fade, w, h))
        n_dots = len(self._cells) if (self._cells is not None and fade > 0) else 0
        n_sel = len(self._sel) if (self._sel is not None and res["selbuf"] is not None) else 0
        self.cell_mode = ("both" if 0 < fade < 1 else "dots") if n_dots else ("picture" if pic_i is not None else "")
        r = dot_radius_px(self.cell_radius_um, self.cell_min_diameter_um, mpp, m)
        sy = -1.0 if self._yup else 1.0
        view = [2 * m / w, sy * 2 * m / h, 2 * dx / w - 1, sy * (2 * dy / h - 1)]
        if n_dots:
            table = (list(self.cell_colors) + [(1.0, 1.0, 1.0, 1.0)] * self.CLASSES)[:self.CLASSES]
            cols = [c * fade for col in table for c in col]                  # premultiplied by the fade
            u = np.array(view + [2 * r / w, 2 * r / h, self.cell_threshold, -1.0 if self.cell_fill else 1.0] + cols,
                         np.float32)
            batch.updateDynamicBuffer(res["dots"][1], 0, u.nbytes, u.tobytes())
        if n_sel:
            rs = max(r, 3.0) * 1.7 + 1.5                         # a white disc showing round the dot
            u = np.array(view + [2 * rs / w, 2 * rs / h, -10.0, -1.0] + list(self.SEL_COLOR) * self.CLASSES, np.float32)
            batch.updateDynamicBuffer(res["sel"][1], 0, u.nbytes, u.tobytes())
        return n_dots, n_sel, pic_i

    def picture_level(self, m):
        """Which picture level to show at `m` device px per slide px: the finest whose squares are at least
        PIC_SQUARE_PX on screen (the coarsest if none is)."""
        for i, (_img, g) in enumerate(self._pic):
            if g * m >= self.PIC_SQUARE_PX:
                return i
        return len(self._pic) - 1

    def _draw_cells(self, cb, w, h, n_dots, n_sel):
        res = self._cell_res
        cb.setGraphicsPipeline(res["ps"])
        cb.setViewport(self._vp)
        if n_sel:                                     # under the dots: a white rim round each selected cell
            cb.setShaderResources(res["sel"][0])
            cb.setVertexInput(0, [(res["quad"], 0), (res["selbuf"], 0)])
            cb.draw(6, n_sel)
        if n_dots:                                    # every cell, one call
            cb.setShaderResources(res["dots"][0])
            cb.setVertexInput(0, [(res["quad"], 0), (res["cells"], 0)])
            cb.draw(6, n_dots)

    def _drop_cells(self):
        res, self._cell_res = self._cell_res, None
        if res is None:
            return
        for k in ("ps", "quad", "cells", "selbuf", "pps", "sampler", "rpbuf"):
            if res[k] is not None:
                res[k].destroy()
        for k in ("dots", "sel", "rp"):
            res[k][0].destroy()
            res[k][1].destroy()
        for tex, srb in res["pic"].values():
            srb.destroy()
            tex.destroy()

    def releaseResources(self):
        """Qt: the GPU device is going away (window closing, reparenting). Release everything made
        on it now: Python wrappers that outlive the device would crash or hang the app on exit."""
        self._drop_cells()
        self._drop_annos()
        self._drop_result()
        self._cells_dirty = self._sel_dirty = self._pic_dirty = self._anno_dirty = self._result_dirty = True
        self._rpts_dirty = True
        self._drop_all()
        for name in ("_ps", "_blank_tile", "_lv_buf", "_sampler"):
            res = getattr(self, name, None)
            if res is not None:
                res.destroy()
            setattr(self, name, None)
        blank = getattr(self, "_blank", None)
        if blank is not None:
            blank[1].destroy()
            blank[0].destroy()
            self._blank = None
        self._rhi = None

    def shutdown(self):
        """The app is quitting: release GPU resources while the device still exists."""
        try:
            self.releaseResources()
        except Exception:
            pass

    def _drop_all(self):
        for tex, srb, _b, _f in self._tex.values():
            srb.destroy()
            tex.destroy()
        self._tex.clear()
        self._first.clear()
        self._bytes = 0
        if self._vbuf is not None:
            self._vbuf.destroy()
            self._vbuf, self._vcap = None, 0

    def _fail(self, message):
        if self.ok is False:
            return
        self.ok = False
        self.error = message
        traceback.print_exc()
        QTimer.singleShot(0, lambda: self.failed.emit(message))

    # ---- textures
    def _make_texture(self, img, batch):
        """A mipmapped texture holding `img`, uploaded with `batch` (sent with this frame)."""
        rhi = self._rhi
        tex = rhi.newTexture(QRhiTexture.Format.BGRA8, QSize(img.width(), img.height()), 1,
                             QRhiTexture.Flag.MipMapped | QRhiTexture.Flag.UsedWithGenerateMips)
        if not tex.create():
            raise RuntimeError("couldn't create a texture")
        batch.uploadTexture(tex, img)                 # QImage RGB32 is B, G, R, x in memory: BGRA8 as is
        batch.generateMips(tex)
        srb = rhi.newShaderResourceBindings()
        srb.setBindings(self._tile_bindings(tex))
        srb.create()
        return tex, srb

    def _tile_bindings(self, tex):
        """A slide tile's shader bindings: the display levels (0) and its texture (1)."""
        return [QRhiShaderResourceBinding.uniformBuffer(0, QRhiShaderResourceBinding.StageFlag.FragmentStage,
                                                        self._lv_buf),
                QRhiShaderResourceBinding.sampledTexture(1, QRhiShaderResourceBinding.StageFlag.FragmentStage,
                                                         tex, self._sampler)]

    def _levels_numbers(self):
        """tile.frag's uniform: black, 1 / (white - black), gamma per channel (0..1 scale); off: all zero."""
        lv = getattr(self.viewer.tile_item, "levels", None)
        if lv is None:
            return np.zeros(12, np.float32)
        lo, scale, gam = lv.shader_numbers()
        return np.array([*lo, 1.0, *scale, 0.0, *gam, 0.0], np.float32)

    def _texture(self, key, img, batch, budget):
        """The bindings for a tile's texture, uploading it if needed and allowed (else None)."""
        got = self._tex.get(key)
        if got is not None:
            got[3] = self._frame
            self._tex.move_to_end(key)
            return got[1]
        if img is None or budget[0] <= 0:
            return None
        if budget[2] >= self.UPLOADS_MIN and time.perf_counter() > budget[1]:
            budget[0] = 0                                # this frame's time is used up
            return None
        budget[0] -= 1
        budget[2] += 1
        tex, srb = self._make_texture(img, batch)
        size = img.width() * img.height() * 4 * 4 // 3
        self._tex[key] = [tex, srb, size, self._frame]
        self._bytes += size
        return srb

    def _evict(self):
        while self._bytes > self.BUDGET and self._tex:
            key, (tex, srb, size, frame) = next(iter(self._tex.items()))
            if frame == self._frame:                  # everything left is in use this frame
                break
            del self._tex[key]
            self._first.pop(key, None)
            srb.destroy()
            tex.destroy()
            self._bytes -= size

    def _upload_s(self):
        """Seconds per frame for making textures (see UPLOAD_SHARE)."""
        try:
            hz = self.screen().refreshRate() if self.screen() is not None else 60.0
        except Exception:
            hz = 60.0
        return self.UPLOAD_SHARE / max(20.0, min(240.0, hz or 60.0))

    # ---- a frame
    def render(self, cb):
        try:
            self._render(cb)
        except Exception as e:
            self._fail(f"{type(e).__name__}: {e}")

    def _render(self, cb):
        t0 = self._t_frame = time.perf_counter()
        rhi = self._rhi
        self._frame += 1
        rt = self.renderTarget()
        size = rt.pixelSize()
        w, h = size.width(), size.height()
        batch = self._pending_batch or rhi.nextResourceUpdateBatch()
        self._pending_batch = None
        quads = []                                    # (bindings, 4 corners in its pane's device px, opacity, pane w, h)
        more = False
        v = self.viewer
        n_dots = n_sel = n_fill = n_line = n_rp = 0
        pic_i = res_i = None
        ranges = []                                   # per pane: (first quad, end quad, QRhiViewport)
        active_vp = QRhiViewport(0, 0, w, h)
        aw, ah = w, h
        panes = self._panes(w, h) if w > 0 and h > 0 else []
        if panes:
            # [uploads left, time limit, uploads made]: shared by every pane (see _texture)
            budget = [self.UPLOADS_MAX, self._t_frame + self._upload_s(), 0]
            for p in panes:
                x, y, pw, ph = p["rect"]
                vp = QRhiViewport(x, h - y - ph, pw, ph)        # QRhi's viewports count from the bottom left
                first = len(quads)
                more = self._layout(p["slide"], p["t"], pw, ph, batch, quads, budget) or more
                ranges.append((first, len(quads), vp))
                if p["active"]:
                    active_vp, aw, ah = vp, pw, ph
            res_i = self._prepare_result(batch, aw, ah, quads)
            n_fill, n_line = self._prepare_annos(batch, aw, ah)
            n_dots, n_sel, pic_i = self._prepare_cells(batch, aw, ah, quads)
            n_rp = self._prepare_rpoints(batch, aw, ah)
        # vertices: two triangles per quad, in its pane's clip space
        n = len(quads)
        if n:
            a = np.array([(*q[1], q[2], q[3], q[4]) for q in quads], np.float32)
            pw, ph = a[:, 9], a[:, 10]
            cx = a[:, 0:8:2] / pw[:, None] * 2 - 1           # corners: top left, top right, bottom left, bottom right
            cy = a[:, 1:8:2] / ph[:, None] * 2 - 1
            if self._yup:
                cy = -cy
            al = a[:, 8]
            vtx = np.empty((n, 6, self.STRIDE), np.float32)
            for k, (c, u, vv) in enumerate(((0, 0, 0), (1, 1, 0), (2, 0, 1), (2, 0, 1), (1, 1, 0), (3, 1, 1))):
                vtx[:, k, 0], vtx[:, k, 1], vtx[:, k, 2], vtx[:, k, 3], vtx[:, k, 4] = cx[:, c], cy[:, c], u, vv, al
            data = vtx.tobytes()
            if self._vbuf is None or self._vcap < len(data):
                if self._vbuf is not None:
                    self._vbuf.destroy()
                self._vcap = max(len(data), 2 * self._vcap, 64 * 6 * self.STRIDE * 4)
                self._vbuf = rhi.newBuffer(QRhiBuffer.Type.Dynamic, QRhiBuffer.UsageFlag.VertexBuffer, self._vcap)
                self._vbuf.create()
            batch.updateDynamicBuffer(self._vbuf, 0, len(data), data)
        u = self._levels_numbers()
        batch.updateDynamicBuffer(self._lv_buf, 0, u.nbytes, u.tobytes())
        cb.beginPass(rt, QColor(theme.CANVAS), QRhiDepthStencilClearValue(1.0, 0), batch)
        for first, end, vp in ranges:                 # each pane's tiles, in its own rectangle
            if end > first:
                cb.setGraphicsPipeline(self._ps)
                cb.setViewport(vp)
                cb.setVertexInput(0, [(self._vbuf, 0)])
                for i in range(first, end):
                    cb.setShaderResources(quads[i][0])
                    cb.draw(6, 1, i * 6, 0)
        self._vp = active_vp                          # the overlays below: the active pane only
        if res_i is not None:                         # an analysis result (feature map), over the slide
            cb.setGraphicsPipeline(self._result_res["ps"])
            cb.setViewport(active_vp)
            cb.setVertexInput(0, [(self._vbuf, 0)])
            cb.setShaderResources(quads[res_i][0])
            cb.draw(6, 1, res_i * 6, 0)
        if n_fill or n_line:                          # annotations: fills, then outlines, over the slide
            self._draw_annos(cb, aw, ah, n_fill if self.anno_fill else 0, n_line)
        if n_rp:                                      # a nucleus result's dots
            res = self._cell_res
            cb.setGraphicsPipeline(res["ps"])
            cb.setViewport(active_vp)
            cb.setShaderResources(res["rp"][0])
            cb.setVertexInput(0, [(res["quad"], 0), (res["rpbuf"], 0)])
            cb.draw(6, n_rp)
        if pic_i is not None:                         # zoomed out: the picture of cells, over the slide
            cb.setGraphicsPipeline(self._cell_res["pps"])
            cb.setViewport(active_vp)
            cb.setVertexInput(0, [(self._vbuf, 0)])
            cb.setShaderResources(quads[pic_i][0])
            cb.draw(6, 1, pic_i * 6, 0)
        if n_dots or n_sel:                           # the cells as dots (one call), selected ones ringed
            self._draw_cells(cb, aw, ah, n_dots, n_sel)
        cb.endPass()
        self._evict()
        self.stats = {"ms": (time.perf_counter() - t0) * 1000, "quads": n, "textures": len(self._tex),
                      "mb": self._bytes / 2 ** 20, "more": more, "cells": n_dots, "selected": n_sel,
                      "cell_mode": self.cell_mode, "result_points": n_rp, "anno_vertices": n_fill,
                      "anno_segments": n_line, "panes": len(panes),
                      "pane_quads": [end - first for first, end, _vp in ranges]}
        if self.ok is None:
            self.ok = True
            QTimer.singleShot(0, self.ready.emit)
        if more:
            self.update()                             # fading in, or uploads left for the next frames

    def _panes(self, w, h):
        """This frame's panes: [{slide, t (slide px -> the pane's device px), rect (x, y, w, h device px), active}].
        One pane (the whole layer) for a single slide; registered slides: one per slide (SlideViewer.gpu_panes)."""
        v = self.viewer
        lw = max(1, self.width())
        dpr = w / lw
        out = []
        for p in v.gpu_panes():
            s = p["slide"]
            if s is None or not getattr(s, "is_real", False) or s.error:
                continue
            r = p["rect"]                             # logical px, in this layer
            x0, y0 = round(r.x() * dpr), round(r.y() * dpr)
            x1, y1 = round((r.x() + r.width()) * dpr), round((r.y() + r.height()) * dpr)
            if x1 <= x0 or y1 <= y0:
                continue
            t = p["t"] * QTransform.fromTranslate(-r.x(), -r.y()) * QTransform.fromScale(dpr, dpr)
            out.append({"slide": s, "t": t, "rect": (x0, y0, x1 - x0, y1 - y0), "active": p["active"]})
        return out

    def _layout(self, s, tr, w, h, batch, quads, budget):
        """Fill `quads` for one pane (w x h device px) showing slide `s` through `tr` (slide px -> the pane's device
        px; it may turn the slide); True if another frame is needed soon."""
        T = wsi.TILES
        v = self.viewer
        m = linked.scale_of(tr)                       # device px per slide px
        if m <= 0:
            return False
        upright = abs(tr.m12()) < 1e-12 and abs(tr.m21()) < 1e-12 and tr.m11() > 0 and tr.m22() > 0
        # visible part of the slide, in slide px
        vis = linked.visible(tr, w, h, s.width, s.height)
        if vis.isEmpty():
            return False
        icc = v.tile_item.icc and s.has_icc()
        has_icc = s.has_icc()
        level = s.level_for(1.0 / max(1e-9, m))
        top = s.level_count - 1
        more = False
        now = time.perf_counter()
        a, b, c, d, dx, dy = tr.m11(), tr.m12(), tr.m21(), tr.m22(), tr.dx(), tr.dy()

        def corners(x0, y0, x1, y1):
            """A slide rectangle's corners in the pane (top left, top right, bottom left, bottom right)."""
            if upright:
                X0, X1, Y0, Y1 = x0 * a + dx, x1 * a + dx, y0 * d + dy, y1 * d + dy
                return (X0, Y0, X1, Y0, X0, Y1, X1, Y1)
            out = []
            for x, y in ((x0, y0), (x1, y0), (x0, y1), (x1, y1)):
                out += (a * x + c * y + dx, b * x + d * y + dy)
            return tuple(out)

        # the thumbnail, under everything
        thumb_key = ("thumb", id(s), icc)
        if thumb_key not in self._tex:
            pm = s.thumb_pixmap(icc)
            img = pm.toImage().convertToFormat(QImage.Format_RGB32) if not pm.isNull() else None
            srb = self._texture(thumb_key, img, batch, [1, float("inf"), 0]) if img is not None else None
        else:
            srb = self._texture(thumb_key, None, batch, [0, 0.0, 0])
        if srb is not None:
            quads.append((srb, corners(0, 0, s.width, s.height), 1.0, w, h))

        mid_x, mid_y = vis.center().x(), vis.center().y()

        def tiles_of(lv):
            """The level's tiles in view, nearest the center first (they get uploaded first)."""
            ds = s.downsamples[lv]
            c0, c1, r0, r1 = v.tile_item._tile_range(ds, vis, s.level_dims[lv])
            span = wsi.TILE * ds
            cells = [(col, row) for row in range(r0, r1 + 1) for col in range(c0, c1 + 1)]
            cells.sort(key=lambda t: ((t[0] + .5) * span - mid_x) ** 2 + ((t[1] + .5) * span - mid_y) ** 2)
            return ds, cells

        def image_for(lv, col, row):
            """(key, QImage or None): the tile in the wanted colors, else the other (just switched)."""
            key = T.key(s, lv, col, row, icc)
            if key in self._tex:
                return key, None
            img = T.cache.get(key)
            if img is None and has_icc:
                other = T.key(s, lv, col, row, not icc)
                if other in self._tex or other in T.cache:
                    return other, T.cache.get(other)
            return key, img

        # the sharpest coarser level whose tiles are all available covers the view; draw from there
        base = top
        for lv in range(level + 1, top + 1):
            _ds, cells = tiles_of(lv)
            if all((T.key(s, lv, c, r, icc) in self._tex or T.key(s, lv, c, r, icc) in T.cache or
                    (has_icc and (T.key(s, lv, c, r, not icc) in self._tex or T.key(s, lv, c, r, not icc) in T.cache)))
                   for c, r in cells):
                base = lv
                break
        for lv in range(max(base, level), level - 1, -1):           # coarse first, sharpest last
            ds, cells = tiles_of(lv)
            lw, lh = s.level_dims[lv]
            sharp = lv == level
            for col, row in cells:
                key, img = image_for(lv, col, row)
                srb = self._texture(key, img, batch, budget)
                if srb is None:
                    if img is not None:
                        more = True                   # ready but over this frame's upload budget
                    continue
                x0, y0 = col * wsi.TILE, row * wsi.TILE
                x1, y1 = min(lw, x0 + wsi.TILE), min(lh, y0 + wsi.TILE)
                alpha = 1.0
                if sharp and self.FADE_MS > 0:
                    t = self._first.setdefault(key, now)
                    if lv < top:
                        alpha = min(1.0, (now - t) * 1000 / self.FADE_MS)
                        if alpha < 1.0:
                            more = True
                # edges from level pixels, so neighbors share exactly the same value
                quads.append((srb, corners(x0 * ds, y0 * ds, x1 * ds, y1 * ds), alpha, w, h))
        return more
