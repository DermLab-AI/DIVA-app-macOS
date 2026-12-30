"""Main window: slide database | slide viewer | tool panel."""
import math
import sys
import json
import threading
import time
from pathlib import Path

import numpy as np
import shapely

from PySide6.QtCore import QEvent, QObject, QPoint, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtCore import QKeyCombination, QPointF
from PySide6.QtGui import (QAction, QActionGroup, QColor, QCursor, QFont, QFontMetrics, QGuiApplication, QKeySequence,
                           QPainter, QPen, QShortcut)
from PySide6.QtWidgets import (QApplication, QFrame, QMenuBar, QHBoxLayout, QLabel, QLineEdit,
                               QMainWindow, QMenu, QMessageBox, QPushButton, QSizePolicy, QSlider,
                               QSplitter, QToolButton, QVBoxLayout, QWidget)

from . import annotations as anno, cells as cellmod, dialogs, display, features, icons, motion, panels, slides as wsi, theme
from . import align, align_host, doc_tabs, linked, pickers, review_host, slide_database, train_host, widgets
from . import analyze, area_helper, embed_tools, explore_host, exports, guide, history, jobs, quantify, ruler_tool, runs, sessionlog, slide_labels, tissue_model, training_tools
from .branding import APP_FULL_NAME, APP_NAME, APP_VERSION, mac_launcher
from .viewer import DATABASE, SlideViewer, folder_slides

TAB_NAMES = ["Label", "Train", "Explore", "Review"]


def color_name(color):
    """A plain name for a color ("#4fc3c8" -> "cyan"), for the assistant's legend."""
    c = QColor(color)
    h, s, v, _a = c.getHsv()
    if v < 50:
        return "black"
    if s < 45:
        return "white" if v > 200 else "grey"
    for limit, name in ((15, "red"), (40, "orange"), (70, "yellow"), (165, "green"), (200, "cyan"),
                        (255, "blue"), (290, "purple"), (345, "pink")):
        if h < limit:
            return name
    return "red"


def vsep(obj="vsep", h=20):
    f = QFrame()
    f.setObjectName(obj)
    f.setFixedSize(1, h)
    return f


class _HudBar(QFrame):
    """A floating toolbar over the viewer: a see-through widget that paints its own smooth rounded
    panel (no mask, no style-sheet rounding, both of which give jagged or seamed corners at 225 %)."""
    RADIUS = 10

    def __init__(self, parent):
        super().__init__(parent)
        self.setAttribute(Qt.WA_NoSystemBackground)

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(QColor(theme.HUD_LINE), 1))
        p.setBrush(QColor(theme.HUD_BG))
        p.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), self.RADIUS, self.RADIUS)
        p.end()


class _HudPlacer(QObject):
    """Keeps the three floating toolbars in place around the viewer's edges."""

    def __init__(self, viewer, left, bottom, right):
        super().__init__(viewer)
        self.viewer, self.left, self.bottom, self.right = viewer, left, bottom, right
        viewer.installEventFilter(self)

    def eventFilter(self, obj, ev):
        if ev.type() in (QEvent.Resize, QEvent.Show):
            self.place()
        return False

    def place(self):
        """Center each bar along its edge, keeping clear of the label, overview and scale bar."""
        from .viewer import MARGIN, SCALEBAR_H
        w, h = self.viewer.width(), self.viewer.height()
        for bar in (self.left, self.bottom, self.right):
            bar.adjustSize()

        def centred(size, lo, hi):
            return int(max(lo, min((h - size) / 2, hi - size)))

        self.bottom.move((w - self.bottom.width()) // 2, h - self.bottom.height() - MARGIN)
        lbl = self.viewer.label_rect()
        lo = (lbl.bottom() + MARGIN) if lbl else MARGIN
        hi = h - MARGIN - SCALEBAR_H - MARGIN
        self.left.move(MARGIN, centred(self.left.height(), lo, hi))
        ov = self.viewer.right_overview_rect()       # (registered slides: the top-right pane's)
        lo = (ov.bottom() + 4 + MARGIN) if ov else MARGIN
        self.right.move(w - self.right.width() - MARGIN, centred(self.right.height(), lo, h - MARGIN))
        for bar in (self.left, self.bottom, self.right):
            bar.raise_()


class SizePopup(QWidget):
    """Slim one-row slider (1-100, unitless) that opens against the toolbar, drawn like the floating panels
    (Display histograms): the toolbar's fill and edge, a small-capitals title, the value at the right.
    While the handle is held, the pointer shows the brush circle at the chosen size."""
    HEIGHT = 32

    def __init__(self, title, value, on_change, dashed=False, parent=None, preview=True, suffix="", lo=1):
        super().__init__(parent, Qt.Popup | Qt.FramelessWindowHint | Qt.NoDropShadowWindowHint)
        self.preview = preview                     # brush / wand: show the size as the pointer while dragging
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.dashed = dashed
        self._cursor_on = False
        self.setFixedHeight(self.HEIGHT)
        h = QHBoxLayout(self)
        h.setContentsMargins(14, 0, 14, 0)
        h.setSpacing(12)
        h.addWidget(widgets.label(title.upper(), "sectionTitle"))
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(lo, 100)
        self.slider.setValue(value)
        self.slider.setFixedWidth(150)
        h.addWidget(self.slider)
        self.value = widgets.label(f"{value}{suffix}", "body")
        self.value.setFixedWidth(24 + 10 * len(suffix))
        self.value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        h.addWidget(self.value)
        self.slider.valueChanged.connect(lambda x: (self.value.setText(f"{x}{suffix}"), on_change(x), self._show_size()))
        self.slider.sliderPressed.connect(self._show_size)
        self.slider.sliderReleased.connect(self._hide_size)

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(QColor(theme.HUD_LINE), 1))
        p.setBrush(QColor(theme.HUD_BG))
        p.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), _HudBar.RADIUS, _HudBar.RADIUS)
        p.end()

    def _show_size(self):
        if not self.preview or not self.slider.isSliderDown():
            return
        from .viewer import circle_cursor, tool_px
        cur = circle_cursor(tool_px(self.slider.value()), dashed=self.dashed, badge="wand" if self.dashed else "brush")
        if self._cursor_on:
            QApplication.changeOverrideCursor(cur)
        else:
            QApplication.setOverrideCursor(cur)
            self._cursor_on = True

    def _hide_size(self):
        if self._cursor_on:
            QApplication.restoreOverrideCursor()
            self._cursor_on = False

    def closeEvent(self, e):
        self._hide_size()
        super().closeEvent(e)

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Escape, Qt.Key_Return, Qt.Key_Enter):
            self.close()
        else:
            super().keyPressEvent(e)


class SlideOpener(QObject):
    """Reads a slide's file (its size, overview picture, label, color profile) on a thread of its own, then has the
    window open it: a big slide or a slow drive doesn't hold the window up meanwhile. Slides open in the order asked."""
    SAY_MS = 400                                       # longer than this: say that it is being opened
    _read = Signal(object)

    def __init__(self, win):
        super().__init__(win)
        self.win, self.asked = win, []                 # [slide, its file was read]
        self._read.connect(self._ready)

    def open(self, slide):
        if any(s is slide for s, _r in self.asked):
            return
        if not self.asked and (slide in self.win.open_slides or getattr(slide, "_previews_full", False)):
            self.win.open_slide(slide)                 # nothing to wait for
            return
        self.asked.append([slide, False])
        QTimer.singleShot(self.SAY_MS, self, lambda: self._say(slide))

        def work():
            try:
                if Path(slide.path).exists():          # (missing: the window asks where it went)
                    slide.load_previews()
            except Exception as e:
                sessionlog.log("slide", f"reading {slide.name} ahead: {type(e).__name__}: {e}")
            try:
                self._read.emit(slide)
            except RuntimeError:                       # DIVA is closing
                pass
        threading.Thread(target=work, name="open-slide", daemon=True).start()

    def forget(self, slides):
        """These went to the Trash: don't open them after all."""
        self.asked = [a for a in self.asked if not any(a[0] is s for s in slides)]

    def _say(self, slide):
        if any(s is slide and not r for s, r in self.asked):
            self.win.notify(f"Opening {slide.name}…", 60000)

    def _ready(self, slide):
        for a in self.asked:
            if a[0] is slide:
                a[1] = True
        while self.asked and self.asked[0][1]:
            s = self.asked.pop(0)[0]
            if self.win.st_msg.text().startswith("Opening "):
                self.win.st_msg.setText("")
            self.win.open_slide(s)


class MainThreadGC(QObject):
    """Python's garbage collection, run only on the interface thread.

    Python collects reference cycles on whichever thread happens to be allocating when its counters
    fill up, often a tile-reading worker here. A Qt object in such a cycle is then destroyed on that
    worker while the interface thread may be painting, which can crash (seen as a crash during
    startup, collector running on a tile thread). So automatic collection is off, and a timer on the
    interface thread collects whenever Python's own counters say a collection is due, generation by
    generation as Python would (the pattern calibre and pyqtgraph use)."""
    INTERVAL_MS = 1000
    _installed = None

    def __init__(self, parent=None):
        super().__init__(parent)
        import gc
        self.gc = gc
        self.threshold = gc.get_threshold()
        self.runs = [0, 0, 0]                          # collections per generation, for tests
        gc.disable()
        self.timer = QTimer(self, interval=self.INTERVAL_MS, timeout=self.check)
        self.timer.start()

    def settle(self):
        """DIVA is up: what exists now (its modules, its window: most of all objects) stays until it quits, so
        collections skip it. A full one would otherwise go through all of it, and after a while unused Windows may
        have moved that memory to the drive: the window then stood still until it was read back."""
        self.gc.collect()
        self.gc.freeze()

    @classmethod
    def install(cls, parent):
        """Once per process (more windows share it)."""
        if cls._installed is None:
            cls._installed = cls(parent)
        return cls._installed

    def check(self):
        start, before = time.perf_counter(), list(self.runs)
        self._collect()
        secs = time.perf_counter() - start
        if secs >= 0.2:
            depth = max((g for g in range(3) if self.runs[g] != before[g]), default=0)
            sessionlog.log("slow", f"memory clean-up took {secs:.2f} s (depth {depth} of 2)")

    def _collect(self):
        gc, (t0, t1, t2) = self.gc, self.threshold
        c0, c1, c2 = gc.get_count()
        if c0 > t0:
            gc.collect(0)
            self.runs[0] += 1
            if c1 > t1:
                gc.collect(1)
                self.runs[1] += 1
                if c2 > t2:
                    gc.collect(2)
                    self.runs[2] += 1


class MainWindow(display.DisplayControls, QMainWindow):
    def __init__(self):
        super().__init__()
        sessionlog.start()                         # (startup.main has usually started it already)
        if getattr(QApplication.instance(), "_diva_watcher", None) is None:
            QApplication.instance()._diva_watcher = sessionlog.Watcher(QApplication.instance())
        self.gc_guard = MainThreadGC.install(QApplication.instance())
        if getattr(QApplication.instance(), "_diva_dismiss", None) is None:
            QApplication.instance()._diva_dismiss = widgets.DropdownDismiss(QApplication.instance())
            QApplication.instance().installEventFilter(QApplication.instance()._diva_dismiss)
        self.setWindowTitle(APP_NAME)
        self.resize(1600, 960)
        # work that takes time and computing power (not training): one job at a time, in order (jobs.py)
        self.jobs = jobs.JobQueue(self)
        self.jobs_window = None
        self._doc_windows = {}                     # {document: its window} (Help menu)
        self._build_menus()

        root = QWidget()
        root.setObjectName("root")
        v = QVBoxLayout(root)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)

        # DIVA's database: annotations and the slide library (folders, slide entries, Trash)
        self._store = None
        self.library = None
        try:
            from .library import Library
            self._store = anno.AnnotationStore(anno.database_path())
            self.library = Library(self._store, DATABASE)
        except Exception as e:                       # unreadable: show the sample slides, unsaved
            self._db_error = f"{type(e).__name__}: {e}"
            DATABASE.clear()
            sample = wsi.sample_database()
            if sample:
                DATABASE.append(sample)
        self.slides = slide_database.SlideDatabase(DATABASE, folder_slides, self.library)
        self.slides.setMinimumWidth(210)
        self.tools = panels.ToolPanel()
        self.tools.explore.chat.grab_view = self.view_for_assistant

        split = QSplitter(Qt.Horizontal)
        split.setHandleWidth(1)
        split.setChildrenCollapsible(False)
        split.addWidget(self.slides)
        split.addWidget(self._build_centre())
        split.addWidget(self.tools)
        split.setStretchFactor(1, 1)
        split.setSizes([236, 1100, 272])
        # the side panels can be hidden for a bigger viewer: a slim rail stays in their place (panel_toggle)
        from . import panel_toggle
        mid = QHBoxLayout()
        mid.setContentsMargins(0, 0, 0, 0)
        mid.setSpacing(0)
        rail_l, rail_r = panel_toggle.rail("left"), panel_toggle.rail("right")
        mid.addWidget(rail_l)
        mid.addWidget(split, 1)
        mid.addWidget(rail_r)
        v.addLayout(mid, 1)
        v.addWidget(self._build_statusbar())
        self.setCentralWidget(root)
        self.panel_toggles = {
            "left": panel_toggle.PanelToggle(root, self.slides, rail_l, "left", "Database panel", "Ctrl+[",
                                             self.viewer, "view/hide_database"),
            "right": panel_toggle.PanelToggle(root, self.tools, rail_r, "right", "Tools panel", "Ctrl+]",
                                              self.viewer, "view/hide_tools")}
        for t in self.panel_toggles.values():
            t.splitter = split
            t.on_change = self._align_status
        self._panel_actions()
        self._theme_menu()
        split.splitterMoved.connect(lambda *_: self._align_status())
        split.splitterMoved.connect(lambda *_: [t.place() for t in self.panel_toggles.values()])

        motion.install_autohide(self)

        # wiring
        self.opener = SlideOpener(self)
        self.slides.slideActivated.connect(self.opener.open)
        self.slides.slidesRemoved.connect(self._slides_removed)
        self.slides.locateSlide.connect(self.locate_slide)
        self.slides.busy_slides = lambda: {n for j in self.jobs.unfinished() for n in j.slides}
        self.slides.slidesDeleted.connect(self._slides_deleted)
        self.slides.slidesCopied.connect(self._copy_annotations)
        self.slides.slideRenamed.connect(self._slide_renamed)
        self.slides.manageAnnotations.connect(self.manage_annotations)
        self.slides.message.connect(self.notify)
        self.slides.message.connect(lambda _text: self.viewer.viewport().update())      # (its empty text: slides came or went)
        self.tools.annotate.message.connect(self.notify)
        self.tools.ai.message.connect(self.notify)
        QShortcut(QKeySequence.Delete, self.viewer, activated=self.delete_selection,
                  context=Qt.WidgetWithChildrenShortcut)
        # annotations: one document per slide, drawn by the viewer and listed in the Label tab
        self.anno_docs = {}        # id(slide) -> annotations.AnnotationDoc
        self._anno_counts = None   # slide key -> live annotations in the database (read when first needed)
        self.slides.annotation_count = self.annotation_count
        self.slides.embedding_scales = self.embedding_scales
        self._emb_index = None     # safe slide key -> µm/px of its embeddings (scanned from disk when first needed)
        self._blank_doc = anno.AnnotationDoc()
        # cells: one set per slide (cells.CellSet), loaded with the slide, drawn by the viewer's GPU layer
        self.cell_sets = {}        # id(slide) -> CellSet, or None when the slide has none
        self.cell_store = cellmod.CellStore(self._store) if self._store is not None else None
        # PCA feature colors (the Explore tab): profiles and per-slide maps in the database; the newest map of
        # the open slide is shown with the Analysis results button
        self.feature_store = features.FeatureStore(self._store) if self._store is not None else None
        # analysis runs (runs.py): every run on a slide with its analysis ID, record, summary and objects; the
        # Review tab lists the open slide's and shows one of them (its overlay) with the Analysis results button
        self.run_store = runs.RunStore(self._store) if self._store is not None else None
        exports.LOG = exports.ExportLog(self._store) if self._store is not None else None
        self.exports_window = None
        if self.run_store is not None and self.run_store.cleared:
            sessionlog.log("job", f"removed {self.run_store.cleared} results made before analysis runs "
                                  "(a copy kept: annotations.before-runs.sqlite)")
        self._shown_run = {}       # id(slide) -> the ID of the run shown on it (None: none)
        self._overlays = {}        # run ID -> its overlay (see run_overlay)
        self._pca_runs = {}        # id(slide) -> the ID of its PCA run while one runs
        self._wheel_guard = widgets.WheelGuard(self)       # the wheel scrolls panels, never changes their settings
        QApplication.instance().installEventFilter(self._wheel_guard)
        self.review = review_host.ReviewHost(self)
        # aligning slides (registration, align_host.py): the slide list's Registrations…
        self.align = align_host.AlignHost(self)
        if self.align.store is not None and self.library is not None:
            self.align.store.hidden = lambda: {t.anno_key for t in self.library.trash["slides"]}
        self.slides.has_alignment = self.align.has_report
        self.slides.registrations.connect(self.align.open_registrations)
        self.slides.analyze.connect(self.analyze)
        self._last_analysis = None                       # what was picked last in the Analyze window
        self.slides.alignOpen.connect(self.open_registered)
        self.slides.can_link = lambda: self.viewer.gpu is not None and self.viewer.gpu.ok is not False
        self.viewer.paneActivated.connect(self.activate)
        self.viewer.pane_annotations = lambda slide: self.anno_docs.get(id(slide))
        self.tools.annotate.copyAligned.connect(lambda items: self.copy_to_aligned(self.active, items))
        self.tools.annotate.aligned = lambda: self._aligned_with(self.active) is not None
        QApplication.instance().aboutToQuit.connect(self.align.shutdown)
        self.tools.results.host = self.review
        if self.run_store is not None:
            self.run_store.listeners.append(self.review.runs_changed)
        self.runs_window = None
        self.pca_job = None
        ex = self.tools.explore
        ex.library_provider = lambda: (self.library.roots if self.library is not None else DATABASE,
                                       getattr(self, "active", None))
        ex.db_selection_provider = lambda: self.slides.selected_slides() or self.slides.visible_slides()
        ex.selected_rows_provider = self.slides.selected_slides
        self.slides.list.itemSelectionChanged.connect(lambda: ex._update_count() if ex.isVisible() else None)
        ex.runRequested.connect(self.run_pca)
        ex.embedRequested.connect(self.make_embeddings)
        ex.embedHereRequested.connect(lambda sl, sc: self.make_embeddings(sl, sc, here=True))
        ex.embedding_status_provider = self._embedding_status
        ex.embedding_mask_provider = lambda s, sc: features.embedding_mask(
            self._cell_key(s), max(features.SCALES.get(sc, features.FEAT_MPP), s.mpp or 0.5))
        ex.mask_id_provider = lambda: self._mask_spec()[3]
        ex.tissue_combo.filler = self._tissue_choices
        ex.inside_combo.filler = self._layer_choices
        ex.cancelRequested.connect(lambda: self.pca_job is not None and self.pca_job.cancel())
        if self.feature_store is not None:
            ex.set_profiles(self.feature_store.profiles())
        # clusters, similar tissue, slide labels and MIL classification (explore_host.py)
        self.embed_store = embed_tools.EmbedStore(self._store) if self._store is not None else None
        self.slide_labels = slide_labels.LabelStore(self._store) if self._store is not None else None
        self.history = history.History()                 # Ctrl+Z for what isn't an edit of one slide
        self.slides.record = self.history.push
        if self.slide_labels is not None:
            self.slide_labels.record = self.history.push
        self.explore = explore_host.ExploreHost(self)
        self.slides.label_entry = lambda sel: ("Set label…", lambda: self.explore.label_slides(list(sel)),
                                               bool(sel) and self.slide_labels is not None)
        # tissue classifiers (the Train tab): saved in the database, trained and run on worker threads
        self.model_store = tissue_model.ModelStore(self._store) if self._store is not None else None
        self.quantify = quantify.QuantifyHost(self)     # Analyze… > Quantify (quantify.py)
        self.tissue_job = None
        tr = self.tools.ai
        tr.host = train_host.TrainHost(self)
        tr.changed.connect(lambda m: self.model_store is not None and self.model_store.save(m))
        tr.resolutionPreview.connect(self._preview_resolution)
        tr.set_models(self.model_store.all() if self.model_store is not None else [])
        tr.tools_box.working.connect(self._setup_working)
        tr.previewToggled.connect(self.live_preview.setChecked)      # the tab's Live Preview button: the same switch
        QTimer.singleShot(0, self.refresh_hud)
        # jobs left unfinished when DIVA last closed: offered once the window is up
        self._left_jobs = self._read_left_jobs()
        self._jobs_saved = None if self._left_jobs else "[]"
        if self._left_jobs:
            QTimer.singleShot(800, self.offer_left_jobs)

        QTimer.singleShot(1500, training_tools.note_failed)

        self._autosave = QTimer(self, singleShot=True, interval=600, timeout=self.save_annotations)
        self._save_check = QTimer(self, singleShot=True, interval=1500, timeout=self._check_saved)
        label = self.tools.annotate
        self.viewer.annotationDrawn.connect(self._shape_drawn)
        self.viewer.wandShape.connect(self._wand_shape)
        self.viewer.wandMessage.connect(lambda t: self.notify(t, 3500))
        self.viewer.shapeCut.connect(self._shape_cut)
        self.viewer.shapeReshaped.connect(self._shape_reshaped)
        label.selectionChanged.connect(self.viewer.annotations.set_highlight)
        label.selectionChanged.connect(self._selection_to_wand)
        self._picked_last = "shapes"        # what was selected last (shapes, cells or rulers): what Ctrl+A selects all of
        label.selectionChanged.connect(lambda geoms: geoms and setattr(self, "_picked_last", "shapes"))
        label.zoomRequested.connect(self._zoom_to_shape)
        label.cellClassSelect.connect(self.select_class_cells)
        label.cellsImported.connect(self.add_imported_cells)
        label.cellsSelectAll.connect(self.select_all_cells)
        label.make_cell_set = self._empty_cell_set
        # the Select tool: pick, move, right-click menu, copy / paste, resize (see "selection" below)
        self._shape_clipboard = []          # [(geometry, kind)] copied with Ctrl+C / Cut
        self._cell_clipboard = None         # the cells copied with them (see _copied_cells)
        self.viewer.shapeClicked.connect(self._pick_shape)
        self.viewer.selectionMoved.connect(self._move_selection)
        self.viewer.cellGrabbed.connect(self._grab_cell)
        self.viewer.shapeMenuRequested.connect(self._shape_menu)
        self.viewer.itemMenuRequested.connect(self._item_menu)
        self.viewer.selectionCleared.connect(label.clear_annotation_selection)
        self.viewer.selectionCleared.connect(self.viewer.clear_ruler_selection)
        self.viewer.selectionCleared.connect(lambda: self.select_cells([], "replace"))
        self.viewer.lassoDrawn.connect(self._lasso_select)
        self.viewer.cellPointed.connect(self.add_point_cell)
        self._point_added = None        # the last dot Cell point placed: (when, its document, the undo step)
        self.viewer.doubleZoomed.connect(self._take_back_point)
        self._point_press = None        # a Cell point press on a dot: (its cells, the selection before, the dot)
        self.viewer.cellPressed.connect(self._show_point_press)
        self.viewer.cellPressCancelled.connect(self._cancel_point_press)
        self._cell_brush = None
        self.viewer.cellBrushCancelled.connect(self._cancel_cell_brush)
        self.viewer.cellBrushStarted.connect(self._start_cell_brush)
        self.viewer.cellBrushMoved.connect(self._paint_cells)
        self.viewer.cellBrushFinished.connect(self._finish_cell_brush)
        for target in (self.viewer, label.table):     # not window-wide: text boxes keep their own keys
            for keys, slot in ((("Ctrl+=", "Ctrl++", "Ctrl+Shift+="), lambda: self.resize_selection(1)),
                               (("Ctrl+-",), lambda: self.resize_selection(-1)),
                               (("Ctrl+C",), self.copy_selection), (("Ctrl+X",), self.cut_selection),
                               (("Ctrl+V",), lambda: self.paste_shapes()), (("Ctrl+D",), self.duplicate_selection)):
                for k in keys:
                    QShortcut(QKeySequence(k), target, activated=slot, context=Qt.WidgetWithChildrenShortcut)
            if target is self.viewer:
                QShortcut(QKeySequence("Ctrl+A"), target, activated=self.select_all_here,
                          context=Qt.WidgetWithChildrenShortcut)
            for key, f in ((Qt.Key_Plus, 1), (Qt.Key_Minus, -1)):    # number-pad + and -
                QShortcut(QKeySequence(QKeyCombination(Qt.ControlModifier | Qt.KeypadModifier, key)), target,
                          activated=lambda f=f: self.resize_selection(f), context=Qt.WidgetWithChildrenShortcut)
        QApplication.instance().aboutToQuit.connect(self.save_annotations)
        QApplication.instance().aboutToQuit.connect(sessionlog.end)
        QApplication.instance().aboutToQuit.connect(lambda: self._store is not None and self._store.close())
        self.tools.tabs.currentChanged.connect(self._tab_changed)

        self.open_slides = []      # slides open in tabs, in tab order
        self.active = None         # the slide shown in the viewer
        self.view_states = {}      # per-slide zoom and position
        self.links = []            # registered slides open side by side (linked.LinkGroup), one tab each
        self.closed_stack = []     # recently closed slides, newest last
        QShortcut(QKeySequence("Ctrl+W"), self, activated=lambda: self.close_slide())
        QShortcut(QKeySequence("Ctrl+Shift+T"), self, activated=self.reopen_closed)
        QShortcut(QKeySequence("Ctrl+F"), self, activated=self.slides.focus_search)   # search the slide list
        self.apply_viewer_prefs(dialogs.viewer_prefs())
        self._init_levels()
        if DATABASE:                         # start with no slide open, the first folder selected
            self.slides.select_folder([DATABASE[0]["name"]])
        self._show_empty()

    # ---------------------------------------------------------- chrome
    def _build_menus(self):
        # One top row: just the menus, from the left edge (the name and icon are in the title bar already).
        row = QFrame()
        row.setObjectName("topRow")
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)
        mb = QMenuBar()
        # Keep DIVA's menu actions in the same shortcut context as its viewer.
        mb.setNativeMenuBar(False)
        h.addWidget(mb, 1)
        mb.show()  # macOS initially hides a menu constructed as a native menu bar
        # the dark / light switch, at the far right of the menu row
        self.theme_button = QToolButton()
        self.theme_button.setObjectName("themeButton")
        self.theme_button.setFocusPolicy(Qt.NoFocus)
        self.theme_button.clicked.connect(self.toggle_theme)
        h.addWidget(self.theme_button, 0, Qt.AlignVCenter)
        h.addSpacing(10)
        self._show_theme_button()
        self.setMenuWidget(row)
        spec = {
            "File": ["Add slides…", None, "Import annotations…", "Export…", None, "Quit"],
            # Edit: what can be done to the selection is filled in each time it opens (_fill_edit_menu)
            "Edit": ["Undo", "Redo", None, "Preferences…"],
            "View": ["Fit slide", "Live Preview", None, "Overview"],
            "Analysis": [],                # filled each time it opens (analysis_entries)
            "Jobs": [],                    # filled each time it opens (jobs.menu_entries)
            "Help": ["User guide", "Keyboard shortcuts", "How DIVA works", None, "Open session log", "Open log folder",
                     "Copy this session's log", None, "Third-party notices", f"About {APP_NAME}"],
        }
        if mac_launcher() and "--demo" not in sys.argv:
            spec["Help"][:0] = ["Guided demo", None]
        for menu_name, items in spec.items():
            m = mb.addMenu(menu_name)
            if menu_name == "Edit":
                self.edit_menu = m
                self._edit_extra = []
                m.aboutToShow.connect(self._fill_edit_menu)
            if menu_name == "View":
                self.view_menu = m
            if menu_name == "Analysis":
                self.analysis_menu = m
                m.aboutToShow.connect(self._fill_analysis_menu)
            if menu_name == "Jobs":
                self.jobs_menu = m
                m.aboutToShow.connect(self._fill_jobs_menu)
                act = QAction("Show jobs", self, shortcut=QKeySequence("Ctrl+J"), triggered=self.show_jobs_window)
                self.addAction(act)                # Ctrl+J works while the menu is closed
            for it in items:
                if it is None:
                    m.addSeparator()
                elif it == "Guided demo":
                    m.addAction(it, self.open_demo)
                elif it == "Keyboard shortcuts":
                    m.addAction(it, self.open_shortcuts)
                elif it == "Preferences…" and menu_name == "Edit":
                    self._edit_prefs = m.addAction(it, self.preferences)
                elif it == "Quit":
                    m.addAction(it, self.close)
                elif it.startswith("About "):
                    m.addAction(it, self._about)
                elif it in ("Undo", "Redo"):   # annotation edits, per slide; text boxes keep their own Ctrl+Z
                    act = m.addAction(it, self.undo if it == "Undo" else self.redo)
                    act.setShortcuts([QKeySequence("Ctrl+Z")] if it == "Undo"
                                     else [QKeySequence("Ctrl+Shift+Z"), QKeySequence("Ctrl+Y")])
                    self.addAction(act)            # works while the menu is closed
                elif it == "Preferences…":
                    m.addAction(it, self.preferences)
                elif it == "Open session log":
                    m.addAction(it, lambda: self.open_log())
                elif it == "Open log folder":
                    m.addAction(it, lambda: self.open_log(folder=True))
                elif it == "Copy this session's log":
                    m.addAction(it, self.copy_log)
                elif it == "Add slides…":
                    m.addAction(it, lambda: self.slides.add_slides())
                elif it == "Import annotations…":
                    m.addAction(it, lambda: self.tools.annotate.import_geojson())
                elif it == "Export…":
                    export_menu = m.addMenu("Export")
                    export_menu.aboutToShow.connect(lambda menu=export_menu: self._fill_export_menu(menu))
                elif it == "Fit slide":
                    m.addAction(it, lambda: self.viewer.fit(animated=True))
                elif it == "Overview":         # the same switch as the overlay toolbar's Overview button
                    self.overview_action = m.addAction(it)
                    self.overview_action.setCheckable(True)
                    self.overview_action.setChecked(True)
                    self.overview_action.toggled.connect(
                        lambda v: getattr(self, "minimap_button", None) and self.minimap_button.setChecked(v))
                elif it == "User guide":
                    m.addAction(it, self.open_guide)
                elif it in ("How DIVA works", "Third-party notices"):
                    m.addAction(it, lambda it=it: self.open_doc(guide.METHODS if it.startswith("How") else guide.NOTICES))
                elif it == "Live Preview":     # off at start; shows the fixed preview square in the viewer's center
                    self.live_preview = m.addAction(it)
                    self.live_preview.setCheckable(True)
                    self.live_preview.setShortcut(QKeySequence("Ctrl+L"))
                    self.live_preview.toggled.connect(lambda v: self.viewer.set_layer("tuning", v))
                else:
                    m.addAction(it, lambda *_, it=it: self.notify(f"{it.rstrip('…')}: not available yet"))

    def toggle_theme(self):
        """The button: the other theme, at once (nothing closes or reloads). Going to the theme Windows uses
        goes back to "System", so a stored choice only ever differs from Windows."""
        target = "light" if theme.MODE == "dark" else "dark"
        self.set_theme("system" if target == theme.system_mode() else target)

    def set_theme(self, pref):
        """System, light or dark: saved, shown at once, and the button and View > Theme follow."""
        self._switching_theme(lambda: theme.choose(QApplication.instance(), pref))
        sessionlog.log("view", f"theme {pref} ({theme.MODE})")

    def _switching_theme(self, switch):
        """Run `switch` (about half a second, longer on a slow computer) showing at once that it was asked for:
        the button lit as pressed and the busy pointer, until the new theme is up."""
        QApplication.setOverrideCursor(Qt.WaitCursor)
        self.theme_button.setDown(True)
        self.theme_button.repaint()                  # now: the window can't paint again until the switch is done
        try:
            switch()
        finally:
            self.theme_button.setDown(False)
            self._show_theme_button()
            self.repaint()                           # the new theme is on screen before the pointer goes back
            QApplication.restoreOverrideCursor()

    def _system_theme_changed(self, *_):
        """Windows' light/dark setting changed while DIVA runs: follow it, unless a theme was chosen here."""
        if theme.saved_pref() == "system" and theme.saved_mode() != theme.MODE:
            self._switching_theme(lambda: theme.switch(QApplication.instance(), theme.saved_mode()))
            sessionlog.log("view", f"theme system ({theme.MODE})")

    def _show_theme_button(self):
        """The icon and tooltip name the theme a click gives (a sun in dark, a moon in light)."""
        light = theme.MODE == "light"
        self.theme_button.setIcon(icons.icon("moon" if light else "sun", 16, theme.TEXT_DIM, theme.TEXT,
                                             hover_color=theme.TEXT))
        target = "dark" if light else "light"
        system = "macOS" if sys.platform == "darwin" else "Windows"
        note = f" (as {system})" if theme.system_mode() == target else ""
        self.theme_button.setToolTip(f"Switch to {target} theme{note}")
        for pref, act in getattr(self, "_theme_actions", {}).items():
            act.setChecked(pref == theme.saved_pref())

    def _theme_menu(self):
        """View > Theme: System (follows Windows), Light, Dark; the current choice ticked."""
        m = self.view_menu
        m.addSeparator()
        sub = m.addMenu("Theme")
        group = QActionGroup(self)
        group.setExclusive(True)
        self._theme_actions = {}
        for pref, text in (("system", "System"), ("light", "Light"), ("dark", "Dark")):
            act = sub.addAction(text)
            act.setCheckable(True)
            act.setActionGroup(group)
            act.triggered.connect(lambda _=False, pref=pref: self.set_theme(pref))
            self._theme_actions[pref] = act
        # System names what it gives right now, so "follows Windows" is never a guess
        sub.aboutToShow.connect(lambda: self._theme_actions["system"].setText(
            f"System (now {theme.system_mode()})"))
        self._theme_actions[theme.saved_pref()].setChecked(True)
        QGuiApplication.styleHints().colorSchemeChanged.connect(self._system_theme_changed)

    def _fill_export_menu(self, menu):
        slide = self.active
        labels = self.tools.annotate
        run = self.shown_run(slide) if slide is not None else None
        menu.clear()
        actions = [
            ("Viewer PNG…", self.save_screenshot, slide is not None),
            ("Annotation layers (GeoJSON)…", lambda: labels.export_geojson(), bool(labels.layers)),
            ("Analysis results (CSV)…", lambda: self.review.export_csv(run),
             run is not None and run["kind"] not in runs.PICTURE_KINDS),
            ("Aligned images (OME-TIFF)…", lambda: self.align.open_export(slide),
             slide is not None and self.align.has_report(slide)),
        ]
        for title, action, enabled in actions:
            menu.addAction(title, action).setEnabled(enabled)
        menu.addSeparator()
        menu.addAction("Export history…", self.show_exports_window)

    def _build_centre(self):
        centre = QWidget()
        cv = QVBoxLayout(centre)
        cv.setContentsMargins(0, 0, 0, 0)
        cv.setSpacing(0)

        # open-slide tab strip
        strip = self.tab_strip = doc_tabs.DocTabStrip()   # scrolls sideways when the tabs don't fit
        sh = self.tab_row = strip.row
        self.doc_tabs = {}
        self.doc_empty = widgets.label("No slide open", "faint")
        self.doc_empty.setContentsMargins(8, 0, 0, 0)
        sh.addWidget(self.doc_empty, 0, Qt.AlignVCenter)
        sh.addStretch()
        cv.addWidget(strip)

        self.viewer = SlideViewer()
        cv.addWidget(self.viewer, 1)
        self._build_huds(self.viewer)
        return centre

    def _hud_bar(self, parent, vertical):
        bar = _HudBar(parent)
        bar.setObjectName("hud")
        lay = QVBoxLayout(bar) if vertical else QHBoxLayout(bar)
        lay.setContentsMargins(5, 5, 5, 5)
        lay.setSpacing(2)
        bar.setFixedWidth(40) if vertical else bar.setFixedHeight(40)
        return bar, lay

    def _hud_button(self, lay, icon=None, text=None, tip="", checkable=False, checked=False, slot=None, obj=None,
                    on_color=None, on_press=False):
        b = motion.FadeToolButton()
        b.on_press = on_press
        if icon:
            b.setIcon(icons.icon(icon, 18, theme.TEXT_DIM, on_color or theme.TEXT))
            b.setIconSize(QSize(18, 18))
        if text:
            b.setText(text)
        if obj:
            b.setObjectName(obj)
        b.setToolTip(tip)
        b.setCheckable(checkable)
        b.setChecked(checked)
        if slot:
            b.clicked.connect(slot)
        lay.addWidget(b)
        return b

    def _hud_sep(self, lay, vertical):
        lay.addSpacing(3)
        sep = QFrame()
        sep.setObjectName("hudSep")
        sep.setFixedSize(18, 1) if vertical else sep.setFixedSize(1, 18)
        lay.addWidget(sep, 0, Qt.AlignCenter)
        lay.addSpacing(3)

    def _build_huds(self, parent):
        self.tool_buttons = []

        def tool(lay, key, tip):
            b = self._hud_button(lay, key, tip=tip, checkable=True, checked=key == "pan", obj="tool",
                                 on_press=True)
            b.setIcon(icons.icon(key, 18, theme.TEXT_DIM, theme.TOOL_ON, hover_color=theme.TEXT))
            b.clicked.connect(lambda _=False, k=key, btn=b: self._select_tool(k, btn))
            self.tool_buttons.append(b)
            return b

        # annotation tools (placed on the right edge): draw shapes, then label cells, then select
        left, ll = self._hud_bar(parent, vertical=True)
        # tooltips: the tool's name, then its main actions on one short line
        groups = ((("freehand", "Freehand\nDraw an outline. From an edge: reshape it. Alt: cut"),
                   ("poly", "Polygon\nClick the corners, then the first one. Alt: cut"),
                   ("rect", "Rectangle\nDrag. Shift: square. Alt: cut"),
                   ("oval", "Oval\nDrag. Shift: circle. Alt: cut"),
                   ("wand", "Wand\nBrush over tissue. Wheel: choosier. Alt: cut. Right-click: size")),
                  (("point", "Cell point\nClick: a dot of the selected cell class"),
                   ("brush", "Brush labeler\nPaint dots with the selected cell class. Right-click: size")),
                  (("select", "Select\nClick to select. Drag: pan. Drag a selected one: move"),
                   ("lasso", "Lasso select\nDraw a loop to select")),
                  (("ruler", "Ruler\nDrag to measure. Shift: 15° steps. Drag an end to adjust. Del: remove"),))
        for gi, group in enumerate(groups):
            if gi:
                self._hud_sep(ll, True)
            for key, tip in group:
                b = tool(ll, key, tip)
                if key in self.viewer.tool_sizes:
                    b.setContextMenuPolicy(Qt.CustomContextMenu)
                    b.customContextMenuRequested.connect(lambda _p, k=key, btn=b: self._size_popup(k, btn))

        # bottom: navigation
        bottom, bl = self._hud_bar(parent, vertical=False)
        tool(bl, "pan", "Pan\nDrag. Scroll: zoom")
        self.zoom_controls = [tool(bl, "zoombox", "Zoom to region\nDrag a box")]   # (grayed out while locked)
        self.zoom_controls.append(self._hud_button(bl, "fit", tip="Fit slide", on_press=True,
                                                   slot=lambda: self.viewer.fit(animated=True)))
        self._hud_sep(bl, False)
        self.zoom_controls.append(self._hud_button(bl, "zoom_out", tip="Zoom out", on_press=True,
                                                   slot=lambda: self.viewer.zoom_step(1 / 1.5)))
        self.zoom_readout = QLineEdit("—")
        self.zoom_readout.setObjectName("zoomInput")
        self.zoom_readout.setFixedWidth(58)
        self.zoom_readout.setAlignment(Qt.AlignCenter)
        self.zoom_readout.setToolTip("Magnification\nClick to type one")
        self.zoom_readout.returnPressed.connect(self._apply_typed_mag)
        self.zoom_readout.editingFinished.connect(self._show_mag)
        bl.addWidget(self.zoom_readout)
        self.zoom_controls.append(self.zoom_readout)
        self.zoom_controls.append(self._hud_button(bl, "zoom_in", tip="Zoom in", on_press=True,
                                                   slot=lambda: self.viewer.zoom_step(1.5)))
        self._hud_sep(bl, False)
        for mag in (2, 5, 10, 20, 40):
            self.zoom_controls.append(self._hud_button(bl, text=f"{mag}×", tip=f"Zoom to {mag}×", obj="magButton", on_press=True,
                                                       slot=lambda _=False, m=mag: self.viewer.zoom_to_mag(m)))
        self.viewer.zoomLockChanged.connect(self._zoom_locked)
        self.viewer.zoomRefused.connect(
            lambda: self.notify("Zoom locked while Live Preview is open", 3000))
        self._hud_sep(bl, False)
        self.screenshot_button = self._hud_button(
            bl, "camera", slot=self.save_screenshot,
            tip="Screenshot\nSaves the view to Documents/DIVA/screenshots")

        # overlays and display (placed on the left edge): what is drawn on the slide, then the floating extras
        right, rl = self._hud_bar(parent, vertical=True)
        self.overlay_buttons = {}
        for item in (("annotations", "shapes", "Annotations\nShow or hide", True),
                     ("detections", "cells", "Cells\nShow or hide", True),
                     ("tissue", "layers", "Analysis results\nShow or hide", False),
                     None,
                     ("label", "label", "Slide label\nShow or hide. Drag its corner: resize", True)):
            if item is None:
                self._hud_sep(rl, True)
                continue
            key, icon, tip, on = item
            b = self._hud_button(rl, icon, tip=tip, checkable=True, checked=on, obj="toggle")
            b.toggled.connect(lambda v, k=key: self._set_overlay(k, v))
            self.overlay_buttons[key] = b
            if key == "tissue":                    # right-click: the results' opacity
                b.setToolTip("Analysis results\nShow or hide. Right-click: opacity")
                b.setContextMenuPolicy(Qt.CustomContextMenu)
                b.customContextMenuRequested.connect(lambda _pos, btn=b: self._opacity_popup(btn))
            elif key in ("annotations", "detections"):  # right-click: shading inside the shapes / cells
                b.setToolTip(tip + ". Right-click: shading")
                b.setContextMenuPolicy(Qt.CustomContextMenu)
                b.customContextMenuRequested.connect(lambda pos, k=key, btn=b: self._fill_menu(k, btn, pos))
                self.viewer.set_fill(key, dialogs.settings().value(f"view/fill_{key}", True, type=bool))
        self.minimap_button = self._hud_button(rl, "minimap", tip="Overview\nShow or hide. Drag its corner: resize",
                                               checkable=True, checked=True,
                         slot=self._toggle_minimap, obj="toggle")
        self.icc_button = self._hud_button(rl, "icc", tip="Color profile (ICC)", checkable=True, checked=True,
                                           obj="iccToggle")
        # bright green while the profile is in use; looks off when the slide has no profile to use
        self._icc_icons = (icons.icon("icc", 18, theme.TEXT_DIM, theme.ICC_ON, hover_color=theme.TEXT),
                           icons.icon("icc", 18, theme.TEXT_DIM, theme.TEXT_DIM, hover_color=theme.TEXT_DIM))
        self.icc_button.setIcon(self._icc_icons[0])
        self.icc_button.toggled.connect(self._toggle_icc)
        self.icc_button.setContextMenuPolicy(Qt.CustomContextMenu)
        self.icc_button.customContextMenuRequested.connect(
            lambda pos: widgets._menu(self, self.icc_menu_entries(), self.notify).exec(self.icc_button.mapToGlobal(pos)))
        # display levels (brightness, contrast, gamma per channel): opens the Display window; amber while in use
        self.levels_button = self._hud_button(rl, "levels", tip=self.LEVELS_TIP, checkable=True, obj="levelsToggle")
        self._levels_icons = (self.levels_button.icon(),
                              icons.icon("levels", 18, theme.WARN, theme.WARN, hover_color=theme.WARN),
                              icons.icon("levels", 18, theme.TEXT_DIM, theme.TEXT, badge=theme.WARN))  # kept, paused
        self.levels_button.toggled.connect(self._toggle_display_window)
        self.levels_button.setContextMenuPolicy(Qt.CustomContextMenu)
        self.levels_button.customContextMenuRequested.connect(
            lambda pos: widgets._menu(self, self.levels_menu_entries(), self.notify).exec(self.levels_button.mapToGlobal(pos)))
        # the Live Preview box: an interactive panel rather than a layer, so a group of its own (View > Live Preview
        # and the Train tab's button are the same switch)
        self._hud_sep(rl, True)
        self.live_button = self._hud_button(rl, "tune", tip=self.LIVE_TIP, checkable=True, obj="toggle")
        self.live_button.toggled.connect(self.live_preview.setChecked)
        self.live_preview.toggled.connect(self.live_button.setChecked)
        # each toggle's tooltip and icon when it has something to show, and grayed out when not (refresh_hud)
        self._hud_avail = {}
        for key, b, icon in (("annotations", self.overlay_buttons["annotations"], "shapes"),
                             ("detections", self.overlay_buttons["detections"], "cells"),
                             ("tissue", self.overlay_buttons["tissue"], "layers"),
                             ("live", self.live_button, "tune")):
            faint = icons.icon(icon, 18, theme.TEXT_OFF, theme.TEXT_OFF, hover_color=theme.TEXT_OFF)
            self._hud_avail[key] = {"button": b, "tip": b.toolTip(), "icons": (b.icon(), faint), "state": None}
        theme.on_change(self._recolor_kept_icons)

        self.huds = (left, bottom, right)     # tools, navigation, overlays
        # overlay toggles run down the left edge, the annotation tools down the right edge
        self._hud_placer = _HudPlacer(self.viewer, right, bottom, left)
        self.viewer.overviewChanged.connect(self._hud_placer.place)
        self.viewer.tuningClosed.connect(lambda: self.live_preview.setChecked(False))
        self.live_preview.toggled.connect(lambda _on: QTimer.singleShot(0, self.tools.ai.host.preview_refresh)
                                          if getattr(self.tools.ai, "host", None) else None)

    def _recolor_kept_icons(self):
        """After a theme switch: the HUD icons kept aside to swap in later, in the new colors."""
        self._icc_icons = tuple(icons.recolored(i) for i in self._icc_icons)
        self._levels_icons = tuple(icons.recolored(i) for i in self._levels_icons)
        for d in self._hud_avail.values():
            d["icons"] = tuple(icons.recolored(i) for i in d["icons"])

    def _build_statusbar(self):
        """Bottom row. The slide info starts at the viewer's left edge, in line with the floating
        elements above it; messages appear at the right end."""
        bar = QFrame()
        bar.setObjectName("statusRow")
        h = QHBoxLayout(bar)
        h.setContentsMargins(0, 0, 12, 0)
        h.setSpacing(0)
        self.st_indent = QWidget()
        h.addWidget(self.st_indent)
        self.st_slide = widgets.OneLine()
        self.st_msg = QLabel()
        self.st_msg.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        h.addWidget(self.st_slide, 2)
        # x and y each sit in a fixed-width slot with tabular (equal-width) digits, so they don't jitter
        f = theme.font(11)
        try:
            f.setFeature(QFont.Tag("tnum"), 1)
        except Exception:
            pass
        self.st_x, self.st_y = QLabel(), QLabel()
        for w in (self.st_x, self.st_y):
            w.setFont(f)
            w.setFixedWidth(QFontMetrics(f).horizontalAdvance("y 000,000 µm") + 24)
            h.addWidget(w)
        h.addSpacing(24)
        h.addWidget(self.st_msg, 3)
        # the job running now and how many wait (Jobs menu); click: the Jobs window
        self.st_jobs = widgets.OneLine()
        self.st_jobs.setFont(f)
        self.st_jobs.setCursor(Qt.PointingHandCursor)
        self.st_jobs.setToolTip("Jobs\nClick to see them all (Ctrl+J)")
        theme.styled(self.st_jobs, "color: @TEXT; padding-left: 16px;")   # (red would read as an error)
        self.st_jobs.mousePressEvent = lambda e: (self.tools.tabs.setCurrentWidget(self.tools.ai)
                                                  if self._setup_text and not self.jobs.busy() else self.show_jobs_window())
        self.st_jobs.hide()
        h.addWidget(self.st_jobs, 3)
        self.jobs.changed.connect(self._jobs_changed)
        self.jobs.changed.connect(self._save_jobs)
        # frames drawn per second, read once a second (no work per frame beyond a counter)
        self.st_fps = QLabel("idle")
        self.st_fps.setFont(f)
        self.st_fps.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.st_fps.setFixedWidth(QFontMetrics(f).horizontalAdvance("000 fps") + 24)
        self.st_fps.setToolTip("Frame rate\nWhile the view moves")
        h.addWidget(self.st_fps)
        self._fps_last = (time.perf_counter(), 0)
        self._fps_timer = QTimer(self, interval=1000, timeout=self._show_fps)
        self._fps_timer.start()
        self._msg_timer = QTimer(self, singleShot=True, timeout=lambda: self.st_msg.setText(""))
        self.st_msg.linkActivated.connect(self._error_link)
        if sessionlog.relay is not None:
            sessionlog.relay.error.connect(self.show_error)
        self.viewer.zoomChanged.connect(lambda m: self._show_mag())
        def coords(x, y):
            unit = "µm" if self.viewer.um_per_px() else "px"
            self.st_x.setText(f"x {x:,.0f} {unit}")
            self.st_y.setText(f"y {y:,.0f} {unit}")
        self.viewer.cursorMoved.connect(coords)
        return bar

    def _show_fps(self):
        now, n = time.perf_counter(), self.viewer.frames_drawn()
        t0, n0 = self._fps_last
        self._fps_last = (now, n)
        fps = (n - n0) / max(1e-6, now - t0) if n >= n0 else 0.0
        text = f"{fps:.0f} fps" if fps >= 0.5 else "idle"
        if self.st_fps.text() != text:                 # repaint the label only when it changes
            self.st_fps.setText(text)

    def _panel_actions(self):
        """View > Database panel (Ctrl+[) and Tools panel (Ctrl+]): ticked while shown, the same switch as the
        round buttons on the panels' edges; each panel hidden again if it was when DIVA last closed. Then
        Toolbars (Ctrl+\\): the viewer's three floating toolbars, also remembered."""
        m = self.view_menu
        m.addSeparator()
        from .dialogs import settings
        act = self.toolbars_action = m.addAction("Toolbars")
        act.setCheckable(True)
        act.setChecked(settings().value("view/hide_toolbars", False) not in (True, "true", "1", 1))
        act.setShortcut(QKeySequence("Ctrl+\\"))
        act.toggled.connect(self.set_toolbars_shown)
        self.addAction(act)
        self.set_toolbars_shown(act.isChecked(), remember=False)
        for side in ("left", "right"):
            t = self.panel_toggles[side]
            act = m.addAction(t.name)
            act.setCheckable(True)
            act.setChecked(True)
            act.setShortcut(QKeySequence(t.shortcut))
            act.toggled.connect(lambda on, t=t: t.set_hidden(not on))
            self.addAction(act)                    # works while the menu is closed
            t.action = act
            t.restore()

    def toolbars_shown(self):
        act = getattr(self, "toolbars_action", None)
        return act is None or act.isChecked()

    def set_toolbars_shown(self, on, remember=True):
        """View > Toolbars: the viewer's floating toolbars (tools, navigation, overlays) shown or hidden."""
        act = self.toolbars_action
        if act.isChecked() != bool(on):
            act.blockSignals(True)
            act.setChecked(bool(on))
            act.blockSignals(False)
        is_open = not self.doc_empty.isVisible()
        for bar in self.huds:
            bar.setVisible(bool(on) and is_open)
        if on and is_open:
            self._hud_placer.place()
        if remember:
            from .dialogs import settings
            settings().setValue("view/hide_toolbars", not on)
            sessionlog.log("view", f"toolbars {'shown' if on else 'hidden'}")

    def _align_status(self):
        from .viewer import MARGIN
        x = self.viewer.mapTo(self.centralWidget(), self.viewer.rect().topLeft()).x()
        self.st_indent.setFixedWidth(max(0, x + MARGIN))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        QTimer.singleShot(0, self._align_status)

    def showEvent(self, e):
        super().showEvent(e)
        QTimer.singleShot(0, self._align_status)

    WARN_STARTS = ("Can't", "Couldn't", "Cannot", "Nothing to", "Not enough", "No ")

    def notify(self, text, ms=3500):
        """Show a short message at the right end of the bottom row (and in the session log). One saying something
        couldn't be done ("Can't…", "Couldn't…") shows in amber and stays at least 6 s."""
        sessionlog.log("message", text)
        if self._error_shown:
            return                                 # an error notice stays until it is dismissed
        warn = text.startswith(self.WARN_STARTS)
        self.st_msg.setTextFormat(Qt.PlainText)
        theme.styled(self.st_msg, "color: @WARN;" if warn else "")
        self.st_msg.setText(text)
        self.st_msg.setToolTip(text)
        self._msg_timer.start(max(ms, 6000) if warn else ms)

    _error_shown = False

    def show_error(self, text):
        """An error (from the session log): a red notice in the bottom row that stays until dismissed, with a link
        to the log."""
        self._error_shown = True
        self._msg_timer.stop()
        short = text.splitlines()[0] if text else "an error"
        short = short if len(short) <= 90 else short[:87] + "…"
        import html
        self.st_msg.setTextFormat(Qt.RichText)
        theme.styled(self.st_msg, "color: @ERROR;")
        self.st_msg.setText(f"Something went wrong: {html.escape(short)} &nbsp; "
                            f"<a href='log' style='color:{theme.TEXT}'>Open log</a> &nbsp; "
                            f"<a href='hide' style='color:{theme.TEXT_DIM}'>Dismiss</a>")

    def _error_link(self, which):
        if which == "log":
            self.open_log()
        self._error_shown = False
        self.st_msg.setText("")
        theme.styled(self.st_msg, "")

    def open_log(self, folder=False):
        """Help > Open session log / log folder."""
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices
        sessionlog.flush()
        p = sessionlog.path()
        if p is None:
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(p.parent if folder else p)))

    def open_demo(self):
        """Use a separate process so the demo never shares the current slide library."""
        from PySide6.QtCore import QProcess
        ok, _pid = QProcess.startDetached(str(mac_launcher()), ["--demo"])
        if not ok:
            self.notify("Could not open the guided demo", 6000)

    def open_guide(self):
        """Help > User guide."""
        self.guide_window = self.open_doc(guide.PATH)

    def open_doc(self, path, anchor=""):
        """One of DIVA's documents (guide.PATH, METHODS, NOTICES), formatted, in its own window; that window."""
        if not path.exists():
            self.notify(f"Can't find {path.name}")
            return None
        w = self._doc_windows.get(path)
        if w is None:
            w = self._doc_windows[path] = guide.GuideWindow(self, path)
        w.show()
        w.raise_()
        w.activateWindow()
        w.go(anchor)
        return w

    def copy_log(self):
        """Help > Copy this session's log: its text on the clipboard (to paste into a message)."""
        sessionlog.flush()
        p = sessionlog.path()
        if p is None:
            return
        QApplication.clipboard().setText(p.read_text(encoding="utf-8", errors="replace"))
        self.notify(f"Copied this session's log ({p.name})", 3000)

    # ---------------------------------------------------------- actions
    def save_screenshot(self):
        """Save what the viewer shows (slide, results, cells, annotations, scale bar, label, overview; not
        the floating toolbars) as a PNG in Documents/DIVA/screenshots, named after the slide and the time.
        The PNG also records where it was taken (slide file, center in slide pixels, zoom). Returns the path."""
        v = self.viewer
        img = v.screenshot()
        if img is None:
            self.notify("Open a slide to take a screenshot")
            return None
        folder = anno.data_dir() / "screenshots"
        folder.mkdir(parents=True, exist_ok=True)
        stem = Path(str(getattr(v.slide, "name", None) or getattr(v.slide, "path", None) or "slide")).stem
        stem = "".join(c if c.isalnum() or c in " -_.()" else "_" for c in stem).strip() or "slide"
        base = f"{stem} {time.strftime('%Y-%m-%d %H-%M-%S')}"
        path, k = folder / f"{base}.png", 2
        while path.exists():
            path, k = folder / f"{base} ({k}).png", k + 1
        c = v.mapToScene(v.viewport().rect().center())
        dpr = v.viewport().devicePixelRatioF()
        img.setText("Slide", str(getattr(v.slide, "path", "")))
        img.setText("Center (slide px)", f"{c.x():.1f}, {c.y():.1f}")
        img.setText("Magnification", f"{v.magnification():.3g}x")
        if v.um_per_px():
            img.setText("Microns per image pixel", f"{v.um_per_px() / (v.transform().m11() * dpr):.4g}")
        img.setText("Device pixel ratio", f"{dpr:g}")
        if not img.save(str(path), "PNG"):
            self.notify(f"Couldn't save the screenshot to {folder}")
            return None
        self.notify(f"Screenshot saved: {path.name}")
        exports.record("Screenshot", f"the view at {v.magnification():.3g}x", [path],
                       [getattr(v.slide, "name", "")] if v.slide is not None else [])
        return path

    def view_for_assistant(self):
        """The view as a picture for the LLM assistant: (QImage, µm per image pixel or None, magnification, what
        is drawn over the slide), without the slide label. None without a slide open."""
        v = self.viewer
        img = v.screenshot(label=False)
        if img is None:
            return None
        um = v.um_per_px()
        if um:
            um /= v.transform().m11() * v.viewport().devicePixelRatioF()
        return img, um, v.magnification(), self._overlay_legend()

    def _overlay_legend(self):
        """What is drawn over the slide, in words, so a model can read the colors in the picture: the visible
        annotation layers, cell classes, the analysis result or heat map shown, the Live Preview."""
        v, parts = self.viewer, []
        doc = self.tools.annotate.doc
        if v.annotations.isVisible():
            layers = [f"{l.name} ({color_name(l.color)}, {len(l.annos)} shape{'s' if len(l.annos) != 1 else ''})"
                      for l in doc.layers if l.shown and l.annos]
            if layers:
                parts.append("annotation outlines: " + ", ".join(layers))
        cs = getattr(v, "cells", None)
        if cs is not None and v.cells_shown:
            cells = [f"{name} ({color_name(color)})" for name, color, shown, removed, _run in cs.classes
                     if shown and not removed]
            if cells:
                parts.append("cell dots: " + ", ".join(cells))
        if v.result_shown and v.slide is not None:
            if self.explore.temp_overlay(v.slide) is not None:
                parts.append("a similarity heat map (brighter is more alike)")
            else:
                r = self.shown_run(v.slide)
                if r is not None and r["status"] == "done":
                    classes = [f"{c['name']} ({color_name(c['color'])})"
                               for c in (r.get("summary") or {}).get("classes", []) if c.get("color")]
                    parts.append(f"an analysis result, {r['title']}" + (": " + ", ".join(classes) if classes else ""))
        if v.tuning_visible:
            parts.append("the Live Preview box, showing a model's output on the slide under it")
        return "; ".join(parts)

    def _select_tool(self, key, btn):
        for b in self.tool_buttons:
            b.setChecked(b is btn)
        self.viewer.set_tool(key)
        if key in ("brush", "point"):
            self.tools.tabs.setCurrentWidget(self.tools.annotate)
        if key == "brush":
            self._cell_brush_hint()
        elif key == "point" and self.active is not None:
            cs, label = self.viewer.cells, self.tools.annotate
            k = label.current_class()
            self.notify(f"Click to place a dot as {cs.class_name(k)}" if k is not None else
                        "Click to place an unassigned dot" if label.unassigned_picked() else
                        "Add or pick a cell class in Label > Cells first", 4000)

    def _size_popup(self, key, btn):
        """Right-click on the paintbrush or wand: pick the tool and show a size slider beside it."""
        self._select_tool(key, btn)
        name = {"brush": "Brush size", "wand": "Wand size"}[key]
        self.size_popup = SizePopup(name, self.viewer.tool_sizes[key],
                                    lambda v: self.viewer.set_tool_size(key, v), key == "wand", self)
        bar = self.huds[0]                                       # the tool bar, on the viewer's right edge
        self.size_popup.adjustSize()
        x = bar.mapToGlobal(QPoint(0, 0)).x() - self.size_popup.width()   # touching the toolbar's left edge
        y = btn.mapToGlobal(QPoint(0, btn.height() // 2)).y() - SizePopup.HEIGHT // 2
        self.size_popup.move(x, y)
        self.size_popup.show()

    def _fill_menu(self, key, btn, pos):
        """Right-click on the Annotations or Cells button: shading inside the shapes / cells, on or off."""
        on = self.viewer.annotations.fill if key == "annotations" else self.viewer.cell_fill
        m = QMenu(self)
        act = m.addAction("Shade inside shapes" if key == "annotations" else "Shade inside cells")
        act.setCheckable(True)
        act.setChecked(on)
        act.toggled.connect(lambda v: self.set_fill(key, v))
        m.exec(btn.mapToGlobal(pos))

    def set_fill(self, key, on):
        """Shading inside the shapes ('annotations') or cells ('detections'), remembered for the next session."""
        self.viewer.set_fill(key, on)
        dialogs.settings().setValue(f"view/fill_{key}", bool(on))
        sessionlog.log("view", f"{'shapes' if key == 'annotations' else 'cells'} shading {'on' if on else 'off'}")

    def _opacity_popup(self, btn):
        """Right-click on the Analysis results button: an opacity slider beside it."""
        self.size_popup = SizePopup("Opacity", round(self.viewer.result_opacity * 100),
                                    lambda v: self.viewer.set_result_opacity(v / 100), parent=self,
                                    preview=False, suffix=" %", lo=0)
        self.size_popup.adjustSize()
        bar = btn.parentWidget()
        x = bar.mapToGlobal(QPoint(bar.width(), 0)).x() + 6           # just right of the left toolbar
        y = btn.mapToGlobal(QPoint(0, btn.height() // 2)).y() - SizePopup.HEIGHT // 2
        self.size_popup.move(x, y)
        self.size_popup.show()

    def _preview_resolution(self, mpp):
        """The Train tab's Resolution list: show in the viewer how big one cell of the model's map is."""
        s = getattr(self, "active", None)
        if s is None:
            return
        smpp = s.mpp or 0.5
        read = max(mpp, smpp)                       # never finer than the slide was scanned
        cell_um = read * tissue_model.STRIDE
        self.viewer.show_cell_hint(cell_um / smpp, f"Finest detail: {cell_um:g} µm"
                                                   + ("" if read == mpp else " (scan limit)"))

    def manage_annotations(self, slides):
        """The annotations manager for these slides (database list or folder: right-click)."""
        if not slides:
            return
        from .anno_manager import AnnotationManager
        dlg = AnnotationManager(slides, self, self)
        try:
            dialogs.dark_title_bar(dlg)
        except Exception:
            pass
        self.anno_manager = dlg                       # (tests reach it while it is open)
        dlg.exec()
        self.anno_manager = None
        self.save_annotations()
        self._anno_counts = None                      # the slide list's annotation marks
        self.slides.list.viewport().update()

    def _tab_changed(self, idx):
        tab = self.tools.tabs.widget(idx)
        self._show_run_scope()
        if tab is self.tools.results and self.review.stale:
            self.review.refresh()
        if tab is self.tools.ai:
            self.tools.ai.refresh_counts()
        elif tab is self.tools.annotate and self.viewer.cells and self.viewer.result_shown and self._raw_nuclei_result():
            self.overlay_buttons["detections"].setChecked(True)

    def _show_run_scope(self):
        train = self.tools.ai
        self.viewer.show_run_scope = (self.tools.tabs.currentWidget() is train and train.model is not None
                                      and train.run_scope.currentData() == "view")
        self.viewer.viewport().update()

    def locate_slide(self, slide, path=None):
        """Point a slide whose file was moved or renamed at the file's new place. Everything DIVA keeps about it is
        filed under its ID, so it all comes back. True once it is found."""
        from PySide6.QtWidgets import QFileDialog
        from . import chrome
        if self.library is None:
            return False
        if path is None:
            start = Path(slide.path).parent
            exts = " ".join("*" + e for e in wsi.SLIDE_EXTENSIONS)
            path, _ = QFileDialog.getOpenFileName(self, f"Locate {slide.name}",
                                                  str(start if start.exists() else Path.home()),
                                                  f"Slide files ({exts});;All files (*)")
            if not path:
                return False
        probe = wsi.RealSlide(path)
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            readable = probe.open() is not None
        finally:
            QApplication.restoreOverrideCursor()
        if not readable:
            self.notify(f"Can't open {Path(path).name}: {probe.error}", 8000)
            return False
        row = self.library.store.db.execute("SELECT width, height FROM slides WHERE key=?", (slide.anno_key,)).fetchone()
        was = tuple(row) if row and row[0] and row[0] > 1 else None
        if was and was != (probe.width, probe.height) and not chrome.ask(
                self, "A different slide?",
                f"{Path(path).name} is {probe.width:,} × {probe.height:,} px, but {slide.name} was "
                f"{was[0]:,} × {was[1]:,} px. Its annotations would be in the wrong places.\n\nUse this file anyway?",
                "Use it"):
            return False
        found = self.library.relocate(slide, probe.path)
        for s in found:
            doc = self.anno_docs.get(id(s))
            if doc is not None:
                doc.slide_path = str(s.path)
        self.slides.list.viewport().update()
        more = len(found) - 1
        self.notify(f"Found {slide.name}" + (f", and {more} more slide{'s' if more != 1 else ''} moved with it" if more else ""))
        return True

    def open_slide(self, slide):
        """Open a slide in a new tab, or switch to its tab if it is already open."""
        if (slide not in self.open_slides and self.library is not None and getattr(slide, "lib_id", None) is not None
                and not Path(slide.path).exists()):
            from . import chrome
            if not chrome.ask(self, "Slide file not found",
                              f"DIVA can't find {slide.name}. It was at:\n{slide.path}\n\nIf the file was moved or "
                              "renamed, show DIVA where it is now.", "Locate file…") or not self.locate_slide(slide):
                return
        if slide not in self.open_slides:
            self._add_tab(slide, len(self.open_slides))
        self.activate(slide)

    def _add_tab(self, slide, i):
        """A tab for a slide being opened, at position i of the open slides."""
        self.open_slides.insert(i, slide)
        tab = doc_tabs.DocTab(slide.name)
        tab.clicked.connect(lambda s=slide: self.activate(s))
        tab.closed.connect(lambda s=slide: self.close_slide(s))
        tab.setContextMenuPolicy(Qt.CustomContextMenu)
        tab.customContextMenuRequested.connect(lambda pos, s=slide, t=tab: self._tab_menu(s, t, pos))
        self.tab_row.insertWidget(i, tab)
        self.doc_tabs[id(slide)] = tab

    def _tab_count(self):
        return len(self.doc_tabs)

    def activate(self, slide, force=False):
        if self.active is slide and not force:
            return
        g = self._link_of(slide)
        prev = self.active
        switch = None              # another pane of the same registered slides: (scale, center) it showed
        if g is not None and prev is not None and prev is not slide and g.index(prev) is not None \
                and self.viewer.link is g:
            k = g.index(slide)
            t = self.viewer.pane_transform(k)
            if t is not None:
                inv, ok = t.inverted()
                if ok:
                    # Match the integer center pixel that QGraphicsView uses for pointer locations.
                    switch = (linked.scale_of(t), inv.map(QPointF(self.viewer.pane_rects()[k].center())))
        if prev is not None:
            self.view_states[id(prev)] = self.viewer.view_state()
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            if g is not None:
                g.active = g.index(slide)
                self.viewer.set_link(g)
            elif self.viewer.link is not None:
                self.viewer.set_link(None)
            self.viewer.load(slide)
        except Exception as e:                     # a file OpenSlide can't read: say so and close its tab
            QApplication.restoreOverrideCursor()
            self.notify(f"Can't open {slide.name}: {e}", 8000)
            self.close_slide(slide)                # the previous slide stays active
            self.closed_stack.remove(slide)
            return
        QApplication.restoreOverrideCursor()
        if switch is not None:
            scale, anchor = switch
            viewport = self.viewer.viewport().rect()
            # centerOn uses the geometric center. Keep the same pixel under the center cursor
            # even on an even-sized pane, where QRect.center() rounds down.
            offset = QRectF(viewport).center() - QPointF(viewport.center())
            self.viewer._set_view(scale, anchor + offset / scale)
        elif id(slide) in self.view_states:
            self.viewer.restore_view(self.view_states[id(slide)])
        self.active = slide
        sessionlog.log("slide", f"shown: {slide.name} ({getattr(slide, 'path', '')}), {slide.width:,} x "
                                f"{slide.height:,} px, {slide.mpp or 'no'} µm/px, "
                                f"{getattr(slide, 'reader', '') or type(slide).__name__}")
        self._show_doc(self.annotation_doc(slide))
        self._show_cells(self.cell_set(slide))
        self._show_result(slide)
        self._refresh_tabs()
        self._set_open_state(True)
        self.st_slide.setText(self.slide_info(slide))
        self._refresh_icc()
        self._refresh_levels()
        self._refresh_live()
        self.slides.mark_open(slide)
        self._set_title()

    def _set_title(self):
        """The window title: the active slide, then the app ("CMU-1.svs – DIVA"), as Windows apps name their document."""
        self.setWindowTitle(f"{self.active.name} – {APP_NAME}" if self.active is not None else APP_NAME)

    # ---------------------------------------------------------- annotations
    def annotation_doc(self, slide):
        """The slide's annotations, loaded from the annotation database the first time."""
        doc = self.anno_docs.get(id(slide))
        known = self._slide_read(slide)
        size = (slide.width, slide.height) if known else (0, 0)
        if doc is None:
            try:
                if self._store is None:
                    self._store = anno.AnnotationStore(anno.database_path())
                doc = self._store.load(slide.path, slide.mpp, slide.name, size,
                                       key=getattr(slide, "anno_key", None))
            except Exception as e:                           # database unreadable: work unsaved, say so
                self.notify(f"Couldn't read the annotations of {slide.name}: {e}", 8000)
                doc = anno.AnnotationDoc(None, None, slide.mpp, slide.name, size)
            doc.listeners.append(self._doc_edited)
            self.anno_docs[id(slide)] = doc
            sessionlog.log("annos", f"loaded: {slide.name}, {len(doc.layers)} layers, "
                                    f"{sum(len(l.annos) for l in doc.layers):,} shapes; size {tuple(doc.size)}, "
                                    f"{doc.mpp or 'no'} µm/px" + ("" if known else " (slide not opened yet)"))
        elif known and (doc.mpp is None or tuple(doc.size) != size):
            # loaded before the slide was opened (Annotations window, copying): now its real size is known
            sessionlog.log("annos", f"{slide.name}: size {tuple(doc.size)} -> {size}, pixel size {doc.mpp} -> "
                                    f"{doc.mpp or slide.mpp} (the slide has been opened)")
            if doc.mpp is None:
                doc.mpp = slide.mpp
            doc.size = size
        if known:
            doc.origin = tuple((getattr(slide, "bounds", None) or (0, 0))[:2])
        return doc

    @staticmethod
    def _slide_read(slide):
        """Whether a slide's size and pixel size have been read (a library slide: once opened; before that it
        says 1 x 1 px and no pixel size, which annotations must not take as real: they'd be cut to 1 x 1 px)."""
        return getattr(slide, "_osr", True) is not None

    # ---------------------------------------------------------- PCA feature colors (Explore tab)
    def _library_slides(self):
        if self.library is not None:
            return self.library.all_slides()
        return [s for n in DATABASE for s in folder_slides(n)]

    def shown_run(self, slide):
        """The analysis run shown on a slide (its newest finished one until another is picked in the Review tab),
        or None."""
        if slide is None or self.run_store is None:
            return None
        key = self._cell_key(slide)
        if id(slide) not in self._shown_run:
            rs = self.run_store.for_slide(key)
            self._shown_run[id(slide)] = rs[0]["id"] if rs else None
        rid = self._shown_run[id(slide)]
        r = self.run_store.get(rid) if rid is not None else None
        if r is None or r["status"] != "done" or r["slide"] != key:
            rs = self.run_store.for_slide(key)          # (deleted): the newest left
            r = rs[0] if rs else None
            self._shown_run[id(slide)] = r["id"] if r else None
        return r

    def run_overlay(self, r):
        """A run's overlay for the viewer: an area or PCA run's picture (feature_maps row) with its class map, or
        a nucleus run's points. Read once, then kept."""
        if r is None:
            return None
        if r["id"] not in self._overlays:
            ov = None
            try:
                if r["kind"] in runs.POINT_KINDS:
                    o = self.run_store.objects(r["id"])
                    if o is not None:
                        classes = (r.get("summary") or {}).get("classes") or [{}]
                        colors = [c.get("color", "#4fc3c8") for c in classes]
                        ov = {"points": (o["cx"], o["cy"]), "color": colors[0], "name": r["title"], "kind": r["kind"]}
                        if r["kind"] == "phenotype":
                            ov.update(point_classes=o["cls"], point_colors=colors)
                elif r.get("map_id") is not None and self.feature_store is not None:
                    ov = self.feature_store.map_by_id(r["map_id"])
                    if ov is not None and r["kind"] == "clusters":     # raw clusters shown as their clustering says
                        ov = self.explore.cluster_overlay(r, ov)
            except Exception as e:
                self.notify(f"Couldn't read run {r['id']}: {e}", 8000)
            if ov is not None:
                ov["run"] = r["id"]
            self._overlays[r["id"]] = ov
        return self._overlays[r["id"]]

    def feature_map(self, slide):
        """The overlay of the run shown on the slide, or None."""
        return self.run_overlay(self.shown_run(slide)) if slide is not None else None

    def show_run(self, slide, rid):
        """Show run `rid` on the slide (the Review tab's pick)."""
        self._shown_run[id(slide)] = rid
        if hasattr(self, "explore"):
            self.explore.clear_temp()               # (a similar-tissue heat map gives way to the run)
        if slide is self.active:
            self._show_result(slide, show_raw_nuclei=True)

    def _raw_nuclei_result(self):
        return (self.viewer.result or {}).get("kind") == "nuclei"

    def _set_overlay(self, key, visible):
        self.viewer.set_layer(key, visible)
        # Editable dots and the raw detector overlay contain the same points.
        if visible and key in ("detections", "tissue") and self._raw_nuclei_result():
            other = "detections" if key == "tissue" else "tissue"
            self.overlay_buttons[other].setChecked(False)

    def _show_result(self, slide, show_raw_nuclei=False):
        m = self.feature_map(slide) if slide is not None else None
        temp = self.explore.temp_overlay(slide) if hasattr(self, "explore") else None
        if temp is not None:                        # a similar-tissue heat map not kept yet (explore_host.py)
            m = temp
        self.viewer.set_result(m)
        self.refresh_hud(("tissue",))
        self.tools.ai._refresh_state()
        self.review.refresh()
        self.tools.explore.refresh()                # (its Run buttons and lists follow the open slide)
        if m is not None:
            if self._raw_nuclei_result() and not show_raw_nuclei and (
                    self.viewer.cells or self.shown_run(slide)["record"].get("editable_nuclei")):
                self.overlay_buttons["tissue"].setChecked(False)
                self.overlay_buttons["detections"].setChecked(True)
            else:
                self.overlay_buttons["tissue"].setChecked(True)
                if self._raw_nuclei_result():
                    self.overlay_buttons["detections"].setChecked(False)

    def edit_menu_entries(self):
        """Edit's middle part: what can be done to the selection (cells or shapes), the same as their right-click
        menus; grayed when nothing is selected. The keys are shown, not set (the viewer and table own them)."""
        label = self.tools.annotate
        doc = self._doc() if self.active is not None else None
        can_paste = doc is not None and bool(self._shape_clipboard or self._cell_clipboard)
        paste = ("Paste\tCtrl+V", lambda: self.paste_shapes(), can_paste)
        if doc is not None and len(self.viewer.cell_selection):
            entries = self.cell_menu_entries()[2:]                    # (without the "n cells selected" line)
            return [paste if e and e[0].startswith("Paste") else e for e in entries]
        if doc is not None and label.selected_annotations():
            entries = self.shape_menu_entries(0, 0)
            return [paste if e and e[0].startswith("Paste") else e for e in entries]
        layer = doc.layers[doc.active] if doc is not None and doc.layers else None
        return [("Cut\tCtrl+X", None, False), ("Copy\tCtrl+C", None, False), paste,
                ("Duplicate\tCtrl+D", None, False), None,
                (f"Select all in {layer.name}\tCtrl+A" if layer else "Select all\tCtrl+A",
                 lambda: label.table.selectAll(), bool(layer and layer.annos)),
                None, ("Delete\tDel", None, False)]

    def _fill_edit_menu(self):
        m = self.edit_menu
        for a in self._edit_extra:
            m.removeAction(a)
        old = getattr(self, "_edit_tmp", None)
        if old is not None:
            old.deleteLater()
        self._edit_tmp = widgets._menu(m, self.edit_menu_entries(), self.notify)
        before = m.actions()[m.actions().index(self._edit_prefs) - 1]      # the line above Preferences
        self._edit_extra = list(self._edit_tmp.actions())
        for a in self._edit_extra:
            m.insertAction(before, a)
        sep = QAction(m)
        sep.setSeparator(True)
        m.insertAction(before, sep)
        self._edit_extra.append(sep)

    def analysis_entries(self):
        """The Analysis menu: the Analyze window for the slides selected in the slide list (else the open slide), and
        every run so far."""
        sel = self.slides.selected_slides() or ([self.active] if self.active is not None else [])
        n = len(sel)
        return [(f"Analyze {n} slides…" if n > 1 else "Analyze…", lambda: self.analyze(sel), n > 0),
                ("Analysis runs…", self.show_runs_window)]

    def _fill_analysis_menu(self):
        self.analysis_menu.clear()
        widgets.fill_menu(self.analysis_menu, self.analysis_entries(), self.notify)

    def open_shortcuts(self):
        """Help > Keyboard shortcuts: the user guide at its shortcuts table."""
        heads = guide.to_html(guide.PATH.read_text(encoding="utf-8"))[1] if guide.PATH.exists() else []
        self.guide_window = self.open_doc(guide.PATH, next((guide.slug(t) for _l, t in heads
                                                            if t.endswith("Keyboard shortcuts")), ""))

    def _fill_jobs_menu(self):
        """The Jobs menu as it is now (see jobs.menu_entries)."""
        m = self.jobs_menu
        m.clear()
        for e in jobs.menu_entries(self.jobs, self.show_jobs_window):
            if e is None:
                m.addSeparator()
                continue
            text, f, on = e
            act = m.addAction(text)
            if f is not None:
                act.triggered.connect(lambda *_a, f=f: f())
            act.setEnabled(on)

    def closeEvent(self, e):
        """Quitting with jobs running or queued asks first (they would stop and be lost)."""
        q = self.jobs
        setup = self.tools.ai.tools_box.job is not None
        if (q.busy() or setup) and not getattr(self, "_quit_asked", False):
            r, n = q.running(), len(q.queued())
            parts = ([f"{r.title} is running"] if r is not None else []) + \
                    ([f"{n} job{'s' if n != 1 else ''} queued"] if n else []) + \
                    (["The one-time setup is downloading"] if setup else [])
            from . import chrome
            if not chrome.ask(self, "Quit DIVA", f"{'; '.join(parts)}.\n\nQuitting stops them.", "Quit"):
                e.ignore()
                return
            self._quit_asked = True
            sessionlog.log("job", f"quit with jobs unfinished: {'; '.join(parts)}")
        super().closeEvent(e)
        if e.isAccepted():
            self.tools.ai.tools_box.close_down()
            if self.tools.ai.host.engine is not None:
                self.tools.ai.host.engine.clear()             # (its line in the log)
            area_helper.close()
            # the queue as it is now is what the next start offers: jobs stopped on the way out (Align's shutdown
            # stops its job before the database closes) mustn't be saved as gone
            self._save_jobs()
            self._jobs_saved = None

    # ---- jobs across restarts
    def _read_left_jobs(self):
        if self._store is None:
            return []
        try:
            row = self._store.db.execute("SELECT value FROM meta WHERE key='jobs'").fetchone()
            got = json.loads(row[0]) if row and row[0] else []
            return [x for x in got if isinstance(x, dict) and x.get("how")]
        except Exception:
            return []

    def _save_jobs(self):
        """The unfinished jobs' specs, in the database (only when they changed). Not before the jobs left from last
        time have been offered (they would be overwritten)."""
        if self._store is None or self._jobs_saved is None or getattr(self._store, "readonly", False):
            return
        text = json.dumps(self.jobs.unfinished())
        if text == self._jobs_saved:
            return
        self._jobs_saved = text
        try:
            self._store.submit([("INSERT OR REPLACE INTO meta VALUES ('jobs', ?)", (text,))], versioned=False)
        except Exception as e:
            sessionlog.log("job", f"couldn't save the queue: {e}")

    def offer_left_jobs(self, answer=None):
        """Jobs left unfinished when DIVA last closed: Queue again (each asked for again, without its dialog) or
        Discard. `answer`: True / False instead of asking (the checks)."""
        left, self._left_jobs = self._left_jobs, []
        if not left:
            return
        n = len(left)
        lines = "\n".join(f"• {x.get('title', x['how'])}" for x in left[:8]) + (f"\n• and {n - 8} more" if n > 8 else "")
        if answer is None:
            from . import chrome
            answer = chrome.ask(self, "Jobs left from last time",
                                f"{n} job{'s were' if n != 1 else ' was'} left unfinished when DIVA closed:\n{lines}"
                                "\n\nA job that was running starts over.", "Queue again", "Discard")
        self._jobs_saved = "[]"
        sessionlog.log("job", f"{n} jobs left from last time: {'queued again' if answer else 'discarded'}")
        if not answer:
            self._save_jobs_now([])
            return
        missing = []
        for spec in left:
            try:
                ok = self.restore_job(spec)
            except Exception as e:
                sessionlog.log("job", f"couldn't queue again: {spec.get('title')}: {e}")
                ok = False
            if not ok:
                missing.append(spec.get("title", spec["how"]))
        self._save_jobs()
        if missing:
            self.notify(f"Couldn't queue again: {'; '.join(missing[:3])}" + (" …" if len(missing) > 3 else ""), 8000)

    def _save_jobs_now(self, specs):
        self._jobs_saved = json.dumps(specs)
        if self._store is not None and not getattr(self._store, "readonly", False):
            self._store.submit([("INSERT OR REPLACE INTO meta VALUES ('jobs', ?)", (self._jobs_saved,))],
                               versioned=False)

    def slides_by_key(self, keys):
        """The library's slides for these keys (in order), or None if any is gone."""
        have = {self._cell_key(s): s for s in (self.library.all_slides() if self.library is not None else [])}
        out = [have.get(k) for k in keys]
        return None if any(s is None for s in out) else out

    def restore_job(self, spec):
        """Ask for a saved job again (see jobs.py), with what was chosen then. False if it can't be (a slide,
        model or alignment is gone)."""
        how = spec["how"]
        mask = tuple(spec["mask"]) if spec.get("mask") is not None else None
        slides = self.slides_by_key(spec.get("slides", []))
        if slides is None:
            return False
        n = len(self.jobs.jobs)
        if how == "embed":
            self.make_embeddings(slides, spec["scale"], mask=mask)
        elif how == "pca":
            self.run_pca(slides, spec.get("profile_id"), spec.get("center", True), spec["scale"], mask=mask)
        elif how == "clusters":
            self.explore.run_clusters(slides, spec.get("cid"), spec["k"], spec["center"], spec["scale"], mask=mask)
        elif how == "similar":
            self.explore.search_slides(slides, example=spec["example"], mask=mask)
        elif how == "mil_train":
            self.explore.train_prediction(field=spec["field"], scale=spec["scale"], mask=mask)
        elif how == "mil_classify":
            self.explore.run_prediction(slides, mid=spec["model"], mask=mask)
        elif how == "align":
            ref = self.slides_by_key([spec["ref"]])
            if ref is None or self.align.store is None:
                return False
            self.align.queue(slides, ref[0])
        elif how == "export":
            if self.align.store is None or self.align.store.get(spec["alignment"]) is None:
                return False
            self.align.queue_export(self.align.store.get(spec["alignment"]), spec["which"], spec["folder"])
        elif how in ("run", "nuclei"):
            m = next((m for m in (self.model_store.all() if self.model_store is not None else [])
                      if m.get("id") == spec["model"]), None)
            if m is None and how == "nuclei" and spec.get("detector"):
                m = dict(self.tools.ai.host.detector_model(spec["detector"]), min_dist=spec.get("min_dist", 0),
                         mpp=spec.get("mpp"))
            if m is None:
                return False
            region = spec.get("region")
            region = tuple(region) if region is not None else None
            if spec.get("shape"):
                region = runs.LayerArea(region, shapely.from_wkt(spec["shape"]), spec["layer"])
            self.tools.ai.host.run(m, slides, region=region)
        elif how == "tissue":
            self.tools.ai.host.find_tissue(slides)
        elif how == "quantify":
            self.quantify.queue(slides, spec["options"])
        else:
            return False
        return len(self.jobs.jobs) > n

    def show_jobs_window(self):
        """Jobs > Show jobs…: this session's jobs, running, queued and finished."""
        if self.jobs_window is None:
            self.jobs_window = jobs.JobsWindow(self.jobs, self)
        self.jobs_window.show()
        self.jobs_window.raise_()
        self.jobs_window.activateWindow()

    _setup_text = ""

    def _setup_working(self, text):
        """How far the Train tab's one-time download is, seen from every tab."""
        self._setup_text = text
        self._jobs_changed()

    def _jobs_changed(self):
        """The status row's job line: what runs now and how many wait (hidden when nothing does)."""
        q = self.jobs
        r, n = q.running(), len(q.queued())
        if r is None and not n:
            self.st_jobs.setText(self._setup_text, "One-time setup\nWhat training needs. Click for the Train tab")
            self.st_jobs.setVisible(bool(self._setup_text))
            return
        held = not r and q.queued()[0].waiting
        next_job = q.queued()[0] if n else None
        text = (f"{r.text or r.title}" + (f", {r.frac * 100:.0f}%" if r.frac is not None else "")
                if r else next_job.wait_text if held else "Starting…")
        details = (f"Running: {r.title}\n" if r else "") + (f"Next: {next_job.title}\n" if next_job else "")
        self.st_jobs.setText(text + (f", {n} queued" if n else ""), details + "Click for Jobs (Ctrl+J)")
        self.st_jobs.show()

    def show_exports_window(self):
        """File > Export > Export history…: everything DIVA has written out, newest first (see exports.py)."""
        if exports.LOG is None:
            return
        if self.exports_window is None:
            self.exports_window = exports.ExportsWindow(exports.LOG, self)
        self.exports_window.refresh()
        self.exports_window.show()
        self.exports_window.raise_()
        self.exports_window.activateWindow()

    def show_runs_window(self):
        """Analysis > Analysis runs: every run, running and failed ones too."""
        if self.runs_window is None:
            self.runs_window = pickers.RunsWindow(self)
            self.runs_window.rows_provider = self.review.log_rows
        self.runs_window.refresh()
        self.runs_window.show()
        self.runs_window.raise_()
        self.runs_window.activateWindow()

    def embedding_scales(self, slide):
        """The µm/px the slide has embeddings at ([] for none, None while still looking), for the slide list's tip."""
        if self._emb_index is None:                  # looked up in the background: a slow drive holds nothing up
            self._emb_index = got = {}

            def look():
                try:
                    got.update(features.embedded_index())
                except Exception as e:
                    sessionlog.log("embeddings", f"couldn't list the saved embeddings: {e}")
                got[None] = True
            threading.Thread(target=look, name="embedded-index", daemon=True).start()
        if None not in self._emb_index:
            return None
        return self._emb_index.get(features._safe(self._cell_key(slide)), [])

    def _embedding_status(self, slides, scale):
        wanted = features.SCALES.get(scale, features.FEAT_MPP)
        return features.embedding_status([self._cell_key(s) for s in slides],
                                         [max(wanted, s.mpp or 0.5) for s in slides])

    # ---- what is embedded: the Explore tab's Tissue and Inside choices
    def _tissue_models(self):
        """Trained area models (area classifier or segmentation) that can say where the tissue is."""
        return [m for m in (self.model_store.all() if self.model_store is not None else [])
                if m.get("kind") in ("quick", "deep") and m.get("trained") and m.get("head") is not None]

    def _tissue_choices(self):
        return [(f"{m['name']}: {c['name']}", f"{m['id']}:{i}") for m in self._tissue_models()
                for i, c in enumerate(m.get("classes", []))]

    def _layer_choices(self):
        """Layer names on the library's slides, for Inside: [(text, name)]."""
        if self._store is None:
            return []
        self.save_annotations()
        self._store.flush()
        keys = [self._cell_key(s) for s in self._library_slides()]
        return [(f"{n} ({k} slide{'s' if k != 1 else ''})", n)
                for n, _c, k, _ids in tissue_model.layer_names(self._store, keys)]

    def _mask_spec(self, mask=None):
        """(model or None, its class index, Inside layer name or None, mask id) from the Explore tab's choices (or
        `mask`, a job's (tissue, inside) as chosen then); a model that is gone counts as Automatic."""
        tissue, inside = self.mask_now(mask)
        model, ci, mask_id = None, 0, features.TISSUE_AUTO
        if tissue:
            mid, ci = (int(v) for v in tissue.split(":"))
            model = next((m for m in self._tissue_models() if m["id"] == mid), None)
            if model is None or ci >= len(model.get("classes", [])):
                model, ci = None, 0
            else:
                mask_id = f"model {mid} {tissue_model.model_version(model)} {model['classes'][ci]['name']}"
        if inside:
            mask_id += f" | inside {tissue_model._cf(inside)}"
        return model, ci, inside, mask_id

    def _inside_geoms(self, slides, name):
        """Each slide's shapes in its layer called `name` (capitals ignored): {id(slide): geometry}, slides without
        any left out."""
        if self._store is None or not name:
            return {}
        self.save_annotations()
        self._store.flush()
        keys = {id(s): self._cell_key(s) for s in slides}
        ids = next((ids for n, _c, _k, ids in tissue_model.layer_names(self._store, list(keys.values()))
                    if tissue_model._cf(n) == tissue_model._cf(name)), [])
        out = {}
        for s in slides:
            g = tissue_model.class_regions(self._store, keys[id(s)], [ids])[0] if ids else anno.EMPTY
            if not g.is_empty:
                out[id(s)] = g
        return out

    def embed_slides_ok(self, slides, scale, keep=None, mask=None):
        """`slides` without those that would need embeddings made Inside a layer they don't have (said so)."""
        slides = list(slides)
        _m, _c, inside, _id = self._mask_spec(mask)
        if not inside or not slides:
            return slides
        geoms = self._inside_geoms(slides, inside)
        wanted = features.SCALES.get(scale, features.FEAT_MPP)
        out, left = [], 0
        for s in slides:
            stored = features.embedding_mask(self._cell_key(s), max(wanted, s.mpp or 0.5))
            if id(s) in geoms or (stored is not None and (keep is None or keep(stored))):
                out.append(s)
            else:
                left += 1
        if left:
            self.notify(f"Left out {left} slide{'s' if left != 1 else ''} without a layer '{inside}'", 5000)
        return out

    def mask_now(self, mask=None):
        """The Explore tab's Tissue and Inside choice (see explore_tab.mask_choice), unless `mask` is given: a job
        keeps the one there was when it was asked for."""
        return tuple(mask) if mask is not None else tuple(self.tools.explore.mask_choice())

    def make_embeddings(self, slides, scale="coarse", here=False, mask=None):
        """Embeddings for `slides` at `scale` (a worker thread), with the Explore tab's Tissue and Inside: those
        missing, and those made another way (another mask, or by an older DIVA) made again. `here`: Create, for the
        open slide (Slides…: the chosen ones)."""
        mask = self.mask_now(mask)
        mask_id = self._mask_spec(mask)[3]
        keep = lambda m: m == mask_id               # noqa: E731
        asked = list(slides)
        slides = self.embed_slides_ok(asked, scale, keep, mask=mask)
        if asked and not slides:
            return
        self.run_pca(slides, None, True, scale, mode="embed", keep=keep, mask=mask)

    def run_pca(self, slides, profile_id=None, center=True, scale="coarse", mode="pca", keep=None, mask=None):
        """PCA feature colors for `slides` (a worker thread; see features.PcaJob): their embeddings (made where
        missing), then the colors. Queued behind other jobs (jobs.py)."""
        slides = list(slides)
        mask = self.mask_now(mask)
        if mode == "pca":
            asked = slides
            slides = self.embed_slides_ok(slides, scale, mask=mask)
            if asked and not slides:
                return
        n = len(slides)
        what = "Embeddings" if mode == "embed" else "PCA colors"
        keys = [self._cell_key(s) for s in slides]
        spec = ({"how": "embed", "slides": keys, "scale": scale, "mask": list(mask)} if mode == "embed" else
                {"how": "pca", "slides": keys, "profile_id": profile_id, "center": bool(center), "scale": scale,
                 "mask": list(mask)})
        self.queue_job("embed" if mode == "embed" else "pca", f"{what} for {n} slide{'s' if n != 1 else ''}",
                       slides, lambda: self._launch_pca(slides, profile_id, center, scale, mode, keep=keep,
                                                        mask=mask),
                       open_result=None if mode == "embed" else (lambda j: self.open_slide(slides[0])), spec=spec)

    def run_embedding_job(self, kind, title, slides, scale, analysis, on_done, open_result=None, mask=None,
                          spec=None):
        """Another Explore analysis (clusters, similar tissue, MIL classification) as a queued job: the slides'
        embeddings (made where missing), then `analysis(job, toks)` on the worker thread, then `on_done(result)`
        here. `spec`: how to ask for it again after a restart (jobs.py)."""
        slides = list(slides)
        mask = self.mask_now(mask)
        if spec is not None:
            spec = dict(spec, slides=spec.get("slides", [self._cell_key(s) for s in slides]), mask=list(mask))
        self.queue_job(kind, title, slides,
                       lambda: self._launch_pca(slides, None, True, scale, kind, analysis, on_done, mask=mask),
                       open_result=open_result, spec=spec)

    def analyses(self, sel):
        """What the Analyze window offers for `sel` (see analyze.AnalyzeDialog): the ready-made analyses, then every
        saved model, the one open in the Train tab first, then newest first; one that can't run yet says why."""
        sel, tr, ex = list(sel), self.tools.ai, self.explore
        out = []

        def add(key, group, name, about, go, asks=False, why=None):
            out.append({"key": key, "group": group, "name": name, "about": about, "go": go, "asks": asks, "why": why})
        no_detector = None if nuclei_ready(tr.builtin) else "The detector isn't on this computer"
        add("tissue", analyze.READY, "Find tissue", "Outlines the tissue and measures its area",
            lambda: tr.host.find_tissue(sel))
        add("nuclei", analyze.READY, "Find nuclei", "Puts a dot on every nucleus",
            lambda: tr.host.ask_find_nuclei(sel), True, no_detector)
        add("quantify", analyze.READY, "Quantify", "Makes a table of areas, counts and densities from your results",
            lambda: self.quantify.ask(sel), True)
        kinds = {t[0]: t[1] for t in tissue_model.TYPES}
        for m in sorted(tr.models, key=lambda m: (m is not tr.model, -(m.get("id") or 1e12))):
            why = (no_detector if m.get("kind") == "cells" else None) if pickers.model_runnable(m) else "Train it first"
            add(("model", m.get("id")), analyze.SAVED, m["name"], kinds.get(m.get("kind"), "Model"),
                lambda m=m: tr.host.run(m, sel), why=why)
        if self.embed_store is not None:                 # the Explore tab's saved ones
            for i, name, _t, p in self.embed_store.items("prediction"):
                add(("prediction", i), analyze.SAVED, name, f"Slide classification: {p.get('field', '')}",
                    lambda i=i: ex.run_prediction(sel, mid=i))
            for i, name, _t, p in self.embed_store.items("clusters"):
                add(("clusters", i), analyze.SAVED, name, "Tissue clusters",
                    lambda i=i, p=p: ex.run_clusters(sel, i, p.get("k") or 8, p.get("center", True), "coarse"))
        return out

    def analyze(self, slides):
        """Analyze…: pick what to run on `slides`, then its own settings if it has any."""
        slides = list(slides)
        if not slides:
            self.notify("Select slides first", 2500)
            return
        dlg = analyze.AnalyzeDialog(slides, self.analyses(slides), self._last_analysis, self)
        if not dlg.exec():
            return
        e = dlg.chosen()
        self._last_analysis = e["key"]
        e["go"]()

    def queue_job(self, kind, title, slides, launch, **kw):
        """Put a job in the queue (jobs.JobQueue.submit); says so when it has to wait. `slides`: slides or names.
        Returns the Job."""
        ahead = self.jobs.busy()
        j = self.jobs.submit(kind, title, [getattr(s, "name", s) for s in slides], launch, **kw)
        if ahead:
            self.notify(f"Queued: {title} (see the Jobs menu)", 4000)
        return j

    def _launch_pca(self, slides, profile_id, center, scale, mode, analysis=None, on_done=None, keep=None, mask=None):
        """Its turn in the queue: the PCA job, ready to start (the queue starts it). The tissue to embed follows
        the Tissue and Inside chosen when the job was asked for (`mask`)."""
        self._embed_done = on_done
        for s in slides:                        # the scale needs each slide's pixel size
            try:
                s.open()
            except Exception:
                pass
        prof = self.feature_store.profile(profile_id) if (profile_id is not None and self.feature_store) else None
        model, ci, inside, mask_id = self._mask_spec(mask)
        geoms = self._inside_geoms(slides, inside) if inside else {}

        def masker(s, cancel):                  # on the job's thread
            m = features.model_mask(s, model, [ci], cancel) if model is not None else features.tissue_mask(s)
            if inside:
                g = geoms.get(id(s))
                m = features.inside_shapes(m, s, g) if g is not None else np.zeros_like(m)
            return m

        job = features.PcaJob(slides, [self._cell_key(s) for s in slides], prof, center, scale, mode, analysis,
                              masker=masker, mask_id=mask_id, keep=keep)
        self._pca_runs = {}
        if mode == "pca" and self.run_store is not None:      # a run per slide, "running" until its map is made
            for s in slides:
                rec = runs.base_record(s)
                rec.update(backbone=features.MODEL_NAME, scale=scale,
                           mpp=max(features.SCALES.get(scale, 1.0), s.mpp or 0.5), even_out=bool(center),
                           profile={"id": profile_id, "name": (prof or {}).get("name")})
                self._pca_runs[id(s)] = self.run_store.start(self._cell_key(s), "pca", (prof or {}).get("name")
                                                             or "PCA colors", rec)["id"]
        sessionlog.log("job", f"Explore {mode} started: {len(slides)} slides ({', '.join(s.name for s in slides[:5])}"
                              f"{'…' if len(slides) > 5 else ''}), scale {scale}, profile {profile_id}")
        ex = self.tools.explore
        job.progress.connect(ex.set_progress)
        job.finished.connect(self._pca_done)
        job.failed.connect(self._pca_failed)
        self.pca_job = job
        ex.set_running(True)
        ex.set_progress("Starting…", 0.0)
        return job

    def _pca_done(self, result):
        self.pca_job = None
        sessionlog.log("job", f"Explore {result.get('mode')} finished in {result.get('secs', 0):.1f} s on the "
                              f"{result.get('device', '?')}")
        self._emb_index = None                      # new embeddings: the slide list's marks
        self.slides.list.viewport().update()
        ex = self.tools.explore
        ex.set_running(False)
        if result["mode"] == "embed":
            n = result["made"] + result["reused"]
            already = f"; {result['reused']} already had them" if result["reused"] else ""
            on = f" on the {result['device']}" if result["made"] else ""
            ex.set_status(f"Embeddings made for {result['made']} of {n} slide{'s' if n != 1 else ''} in "
                          f"{result['secs']:.0f} s{on}{already}.")
            ex._update_count()
            return
        if result["mode"] != "pca":                 # clusters, similar tissue, MIL classification (explore_host.py)
            done, self._embed_done = getattr(self, "_embed_done", None), None
            if result.get("note"):
                sessionlog.log("job", f"Explore: {result['note'].strip()}")
            if done is not None:
                done(result)
            ex._update_count()
            return
        prof = result["profile"]
        if self.feature_store is not None:
            if result["new"]:
                self.feature_store.add_profile(prof, time.strftime("PCA %Y-%m-%d %H:%M"))
        name = prof.get("name", "PCA")
        pending, self._pca_runs = self._pca_runs, {}
        for slide, img, px in result["maps"]:
            mid = (self.feature_store.add_map(self._cell_key(slide), prof.get("id"), img, px)
                   if self.feature_store is not None else None)
            rid = pending.pop(id(slide), None)
            if rid is not None:
                self.run_store.get(rid)["title"] = name
                self.run_store.finish(rid, None, None, mid, record={
                    "profile": {"id": prof.get("id"), "name": name}, "device": result.get("device"),
                    "secs": result.get("secs"), "map_px": px})
                self._overlays[rid] = {"image": img, "px": px, "name": name, "profile_id": prof.get("id"),
                                       "run": rid}
                self._shown_run[id(slide)] = rid
        for rid in pending.values():
            self.run_store.fail(rid, "no tissue found")
        if self.feature_store is not None:
            ex.set_profiles(self.feature_store.profiles())
        n = len(result["maps"])
        if result.get("note"):
            sessionlog.log("job", f"Explore: {result['note'].strip()}")
        ex.set_status(f"{n} slide{'s' if n != 1 else ''} in {result['secs']:.0f} s, saved as {name}")
        ex._update_count()
        done = [s for s, _i, _p in result["maps"]]
        if self.active not in done and done:
            self.open_slide(done[0])
        self.overlay_buttons["tissue"].setChecked(True)
        self._show_result(self.active)

    def _pca_failed(self, message):
        self.pca_job = None
        pending, self._pca_runs = self._pca_runs, {}
        for rid in pending.values():
            self.run_store.fail(rid, message, cancelled=message == "Canceled")
        sessionlog.log("job", f"Explore job stopped: {message}")
        self._emb_index = None
        self.slides.list.viewport().update()
        self.tools.explore.set_running(False)
        self.tools.explore.set_status(message if message == "Canceled" else f"Couldn't finish: {message}")

    # ---------------------------------------------------------- cells
    def _cell_key(self, slide):
        key = getattr(slide, "anno_key", None)
        return key or anno.AnnotationStore.slide_key(slide.path)

    def cell_set(self, slide):
        """The slide's cells (loaded from the database the first time), or None."""
        if id(slide) not in self.cell_sets:
            cs = None
            if self.cell_store is not None:
                try:
                    cs = self.cell_store.latest(self._cell_key(slide), getattr(slide, "mpp", None))
                except Exception as e:
                    self.notify(f"Couldn't read the cells of {slide.name}: {e}", 8000)
            if cs is not None:
                cs.listeners.append(self._cells_edited)
                if cs.classes_dirty:
                    self._autosave.start()
            self.cell_sets[id(slide)] = cs
        return self.cell_sets[id(slide)]

    def _forget_cell_steps(self, slide, cs):
        """Drop a replaced or removed cell set's edits from the slide's undo history."""
        doc = self.anno_docs.get(id(slide))
        if doc is not None and cs is not None:
            doc._undo = [st for st in doc._undo if getattr(st[1], "cells", None) is not cs]
            doc._redo = [st for st in doc._redo if getattr(st[1], "cells", None) is not cs]

    def add_demo_cells(self, n, seed=None):
        """Cells menu: put N made-up cells on the open slide (replacing its cells), saved like real ones."""
        slide = self.active
        if slide is None:
            self.notify("Open a slide first", 2500)
            return None
        import time as _t
        t0 = _t.perf_counter()
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            old = self.cell_set(slide)
            cs = cellmod.demo_cells(slide, n, self._cell_key(slide), seed=seed)
            cs.listeners.append(self._cells_edited)
            if old is not None:
                self._forget_cell_steps(slide, old)
                if self.cell_store is not None:
                    self.cell_store.remove(old)
            self.cell_sets[id(slide)] = cs
            self._show_cells(cs)
            if self.cell_store is not None:
                self.cell_store.save(cs)
        finally:
            QApplication.restoreOverrideCursor()
        if not self.viewer.cells_shown:
            self.overlay_buttons["detections"].setChecked(True)
        self.notify(f"Added {n:,} demo cells to {slide.name} in {_t.perf_counter() - t0:.1f} s"
                    + (" (replacing its cells)" if old is not None else ""), 4000)
        return cs

    def remove_cells(self):
        """Cells menu: remove the open slide's cells (marked deleted in the database)."""
        slide = self.active
        cs = self.cell_set(slide) if slide is not None else None
        if cs is None:
            self.notify("This slide has no cells", 2500)
            return
        self._forget_cell_steps(slide, cs)
        if self.cell_store is not None:
            self.cell_store.remove(cs)
        self.cell_sets[id(slide)] = None
        self._show_cells(None)
        self.notify(f"Removed {len(cs):,} cells from {slide.name}", 3000)

    def _show_cells(self, cs):
        self.viewer.set_cell_set(cs)
        self.tools.annotate.set_cells(cs)
        if self.active is not None:
            self.tools.ai.host.cell_labels_edited(self._cell_key(self.active))
        self.refresh_hud(("detections",))

    def _empty_cell_set(self, slide=None):
        """Create the set when a slide gets its first dots or cell class."""
        slide = self.active if slide is None else slide
        if slide is None:
            return None
        cs = cellmod.CellSet.from_points(self._cell_key(slide), slide.width, slide.height, [], [], [], [],
                                         name="Cells", classes=[], mpp=getattr(slide, "mpp", None))
        cs.listeners.append(self._cells_edited)
        self.cell_sets[id(slide)] = cs
        if slide is self.active:
            self._show_cells(cs)
        if self.cell_store is not None:
            self.cell_store.save(cs)
        return cs

    def add_point_cell(self, x, y):
        """A click with the Cell point tool: on a dot (as drawn) selects it; elsewhere, right beside one too,
        places a dot of the picked class (with the Unassigned row picked, one with no class)."""
        slide = self.active
        pressed, self._point_press = self._point_press, None
        if slide is None:
            return None
        does, k = self._point_target(x, y)
        if does == "pick":
            if pressed is not None and pressed[2] == k:
                self._grab_cell(k)                      # the press already said what it is
            else:
                self._pick_cell(k)
            return None
        if does == "no class":
            self.notify("Add or pick a cell class in Label > Cells first", 4000)
            return None
        if does == "hidden":
            self.notify("There's already a hidden cell here", 2500)
            return None
        cs = self.cell_set(slide)
        if cs is None:
            cs = self._empty_cell_set(slide)
        self.select_cells([], "replace")
        if k != cellmod.UNASSIGNED and not cs.classes[k][2]:
            cs.set_class_shown(k, True)
        self.overlay_buttons["detections"].setChecked(True)
        name = "unassigned dot" if k == cellmod.UNASSIGNED else f"dot as {cs.class_name(k)}"
        doc = self.annotation_doc(slide)
        step = cs.add_cell(x, y, k)
        doc.push_step(f"add {name}", step)
        self._point_added = (time.monotonic(), doc, step)
        return len(cs) - 1

    def _take_back_point(self):
        """A double-click that zooms: its first click placed a dot, which goes again."""
        added, self._point_added = self._point_added, None
        if added is not None and self.viewer._tool == "point" and time.monotonic() - added[0] < 1.0:
            added[1].take_back(added[2])

    def _point_target(self, x, y):
        """What a Cell point click at slide (x, y) does: ("pick", the cell's row), ("place", class), or why it
        does nothing ("no class" or "hidden", None)."""
        cs = self.cell_set(self.active)
        there = cs.nearest(x, y, self.viewer.cell_point_radius()) if cs is not None else None
        if there is not None:
            if cs.shown(np.array([there[0]]), self.viewer.cell_threshold)[0] and self.viewer.cells_shown:
                return "pick", there[0]
            return "hidden", None
        label = self.tools.annotate
        k = label.current_class()
        if k is None and not label.unassigned_picked():
            return "no class", None
        return "place", cellmod.UNASSIGNED if k is None else k

    def _show_point_press(self, x, y):
        """Cell point pressed: show at once what the click will do (it counts on release)."""
        self._point_press = None
        if self.active is None:
            return
        v = self.viewer
        does, k = self._point_target(x, y)
        if does == "pick":
            self._point_press = (v.cells, v.cell_selection.copy(), k)
            v.set_cell_selection([k])
            self.notify(self._cell_text(v.cells, k), 2500)
        elif does == "place":
            cs = self.cell_set(self.active)
            v.show_ghost(x, y, cellmod.UNASSIGNED_COLOR if k == cellmod.UNASSIGNED or cs is None else cs.classes[k][1])

    def _cancel_point_press(self):
        """The press became a pan: the selection is what it was."""
        pressed, self._point_press = self._point_press, None
        if pressed is not None and pressed[0] is self.viewer.cells:
            self.viewer.set_cell_selection(pressed[1])

    @staticmethod
    def _same_nucleus_px(cs):
        return cellmod.NUCLEUS_MATCH_UM / (cs.mpp or 0.5)

    def _pick_cell(self, row):
        """Make one cell the whole selection, and say what it is."""
        self._grab_cell(row)
        self.notify(self._cell_text(self.viewer.cells, row), 2500)

    def _grab_cell(self, row):
        """A cell becomes the whole selection (clicked, or a drag of it starting)."""
        self.viewer.clear_ruler_selection()
        self.tools.annotate.clear_annotation_selection()
        self.select_cells([row])

    def add_detected_cells(self, slide, x, y, score, run_id=None):
        """Add a detector result to a slide's editable dots, as a class of its own (one undo step)."""
        if not len(x) or getattr(slide, "lib_deleted", False):
            return 0
        cs = self.cell_set(slide)
        if cs is None:
            cs = self._empty_cell_set(slide)
        try:
            count, step = cs.add_nuclei(x, y, score, "Nuclei" if run_id is None else f"Nuclei {run_id}", run_id)
        except ValueError as e:
            self.notify(str(e), 6000)
            return 0
        if step is not None:
            title = f"add nuclei from run {run_id}" if run_id is not None else "add detected nuclei"
            self.annotation_doc(slide).push_step(title, step)
        return count

    def add_imported_cells(self, spots, with_shapes, answer):
        """Cells read from a file (label_tab.import_geojson) as dots on the open slide, in the same undo step as the
        shapes that came with them."""
        slide = self.active
        if slide is None:
            return
        cs = self.cell_set(slide)
        if cs is None:
            cs = self._empty_cell_set(slide)
        inside = [s for s in spots if 0 <= s[0] < slide.width and 0 <= s[1] < slide.height]
        answer["outside"] = len(spots) - len(inside)
        try:
            answer["added"], step = cs.add_imported(inside)
        except ValueError as e:
            answer["error"] = str(e)
            return
        if step is not None:
            doc = self.annotation_doc(slide)
            (doc.join_last if with_shapes else doc.push_step)("import annotations", step)
            self.tools.ai.host.cell_labels_edited(cs.slide_key)
            if not self.viewer.cells_shown:
                self.overlay_buttons["detections"].setChecked(True)

    def add_nuclei_cells(self, run):
        """A saved nucleus run's dots on the open slide again, unless its class is still there."""
        slide = self.active
        if slide is None or run["slide"] != self._cell_key(slide):
            return 0
        cs = self.cell_set(slide)
        if cs is not None and cs.class_of_run(run["id"]) is not None:
            return 0
        objs = self.run_store.objects(run["id"])
        return self.add_detected_cells(slide, objs["cx"], objs["cy"], objs["score"], run["id"]) if objs is not None else 0

    def add_phenotype_cells(self, run):
        """A phenotype run's classed dots (predictions, not labels) on the open slide, in classes of its own: how many."""
        slide = self.active
        if slide is None or run["slide"] != self._cell_key(slide) or getattr(slide, "lib_deleted", False):
            return 0
        objs = self.run_store.objects(run["id"])
        if objs is None or not len(objs["cx"]):
            return 0
        cs = self.cell_set(slide)
        if cs is None:
            cs = self._empty_cell_set(slide)
        if cs.class_of_run(run["id"]) is not None:
            return 0
        classes = [(c["name"], c.get("color", "#888888")) for c in (run.get("summary") or {}).get("classes", [])]
        try:
            added, step = cs.add_predictions(objs["cx"], objs["cy"], objs["cls"], classes, objs["score"], run["id"])
        except ValueError as e:
            self.notify(str(e), 6000)
            return 0
        if step is not None:
            self.annotation_doc(slide).push_step(f"add phenotype run {run['id']} to cells", step)
            self.tools.ai.host.cell_labels_edited(cs.slide_key)
        return added

    def _cell_brush_hint(self):
        cs = self.viewer.cells
        if cs is None or not len(cs):
            self.notify("Find nuclei or place dots first", 4000)
            return
        label = self.tools.annotate
        k = label.current_class()
        if k is None:
            self.notify("Pick a cell class in Label > Cells first", 5000)
        else:
            self.notify(f"Paint nuclei as {cs.classes[k][0]}", 2500)

    def _start_cell_brush(self):
        cs, slide = self.viewer.cells, self.active
        k = self.tools.annotate.current_class()
        if cs is None or not len(cs) or k is None:
            self._cell_brush_hint()
            return
        if not cs.classes[k][2]:
            cs.set_class_shown(k, True)
        self.overlay_buttons["detections"].setChecked(True)
        self._cell_brush = (self.annotation_doc(slide), cs, k, [])

    def _paint_cells(self, ax, ay, bx, by, radius):
        if self._cell_brush is None:
            return
        _, cs, k, edits = self._cell_brush
        rows = cs.brush_rows(ax, ay, bx, by, radius, self.viewer.cell_threshold)
        step = cs.edit(rows, cls=k, confirm_class=True)
        if step is not None:
            edits.append(step)

    def _cancel_cell_brush(self):
        """The press was the first half of a left + right pan: what it painted is taken back, and nothing is recorded."""
        stroke, self._cell_brush = self._cell_brush, None
        for e in reversed(stroke[3] if stroke is not None else []):
            e.apply()

    def _finish_cell_brush(self):
        stroke, self._cell_brush = self._cell_brush, None
        if stroke is None or not stroke[3]:
            return
        doc, cs, k, edits = stroke
        # Segments overlap, so a row can sit in several edits: its first one holds the value before the stroke.
        rows, first = np.unique(np.concatenate([e.idx for e in edits]), return_index=True)
        old_classes = np.concatenate([e.cls for e in edits])[first]
        old_flags = np.concatenate([e.flags for e in edits])[first]
        name = cs.classes[k][0]
        doc.push_step(f"paint {self._n(len(rows), 'cell')} as {name}",
                      cellmod.CellEdit(cs, rows, old_classes, old_flags))
        self.notify(f"Labeled {self._n(len(rows), 'cell')} as {name}", 2500)

    def select_class_cells(self, k):
        """Label tab: select every shown cell of a class (or of a list of classes) on the slide."""
        cs = self.viewer.cells
        ks = k if isinstance(k, (list, tuple)) else [k]
        if cs is None or not ks:
            return
        rows = np.unique(np.concatenate([cs.rows_of_class(q, self.viewer.cell_threshold) for q in ks]))
        self.select_cells(rows)
        what = cs.class_name(ks[0]) if len(ks) == 1 else f"{len(ks)} classes"
        self.notify(f"{self._n(len(rows), 'cell')} selected ({what})", 2500)

    def _cells_edited(self, cs, idx):
        self._autosave.start()
        self.refresh_hud(("detections",))
        self.tools.ai.host.cell_labels_edited(cs.slide_key)

    def _cell_at(self, x, y):
        """The cell under a click at slide (x, y) (only while cells show as dots), or None."""
        v = self.viewer
        if not v.cell_dots_visible():
            return None
        return v.cells.pick(x, y, v.cell_pick_radius(), v.cell_threshold)

    def select_cells(self, rows, mode="replace"):
        """Select cells: "replace", "add", "toggle" or "remove" (as for shapes)."""
        v = self.viewer
        rows = np.asarray(rows, np.int64)
        cur = v.cell_selection
        new = (rows if mode == "replace" else np.union1d(cur, rows) if mode == "add" else
               np.setxor1d(cur, rows) if mode == "toggle" else np.setdiff1d(cur, rows))
        if len(new) or len(cur):
            v.set_cell_selection(new)
        if len(new):
            self._picked_last = "cells"

    def select_all_here(self):
        """Ctrl+A in the viewer with the Select (or Lasso) tool: every shape of the active layer, every cell
        shown or every measurement, whichever kind was selected last. With the ruler: every measurement."""
        v = self.viewer
        if v._tool not in ("select", "lasso", "ruler") or self.active is None:
            return
        doc = self._doc()
        layer = doc.layers[doc.active] if doc is not None and doc.layers else None
        rulers = doc.rulers if doc is not None and v.annotations.isVisible() else []
        cells = self._picked_last == "cells" and v.cells is not None
        if v._tool == "ruler" or rulers and (self._picked_last == "rulers"
                                             or not cells and (layer is None or not layer.annos)):
            if not rulers:
                self.notify("No measurements to select", 2500)
                return
            self.tools.annotate.clear_annotation_selection()
            self.select_cells([], "replace")
            v.select_rulers(rulers)
            self._picked_last = "rulers"
            self.notify(f"{self._n(len(rulers), 'measurement')} selected", 2500)
            return
        if self._picked_last == "cells" and v.cells is not None:
            self.select_all_cells()
            return
        if layer is None or not layer.annos:
            self.notify("No shapes in this layer", 2500)
            return
        self.tools.annotate.table.selectAll()
        self.notify(f"{self._n(len(layer.annos), 'shape')} selected in {layer.name}", 2500)

    def select_all_cells(self):
        cs = self.viewer.cells
        if cs is None:
            self.notify("This slide has no cells", 2500)
            return
        rows = np.flatnonzero(cs.shown(slice(None), self.viewer.cell_threshold))
        self.select_cells(rows)
        self.notify(f"{self._n(len(rows), 'cell')} selected", 2500)

    def _cell_text(self, cs, i):
        d = cs.data[i]
        k = int(d["cls"])
        name = cs.class_name(k)
        hand = k != cellmod.UNASSIGNED and d["flags"] & cellmod.EDITED
        return f"{name}, probability {int(d['prob']) / 255:.2f}" + (" (class set by hand)" if hand else "")

    def _cell_edit(self, label, **kw):
        """Change or delete the selected cells, as one undoable step in the slide's history."""
        v, slide = self.viewer, self.active
        cs, rows = v.cells, v.cell_selection
        if cs is None or not len(rows) or slide is None:
            return None
        e = cs.edit(rows, **kw)
        if e is not None:
            self.annotation_doc(slide).push_step(label, e)
        return e

    def delete_cells(self):
        n = len(self.viewer.cell_selection)
        if self._cell_edit(f"delete {self._n(n, 'cell')}", delete=True) is not None:
            self.viewer.set_cell_selection(None)
            self.notify(f"Deleted {self._n(n, 'cell')} (Ctrl+Z to undo)", 2500)

    def set_cells_class(self, k):
        cs = self.viewer.cells
        n = len(self.viewer.cell_selection)
        name = cs.class_name(k)
        if self._cell_edit(f"make {self._n(n, 'cell')} {name}", cls=k) is not None:
            self.viewer.set_cell_selection(self.viewer.cell_selection)     # rims follow the new rows
            self.notify(f"{self._n(n, 'cell')} now {name} (Ctrl+Z to undo)", 2500)

    def delete_selection(self):
        """Delete: the selected cells, shapes and measurements (one undo step for all)."""
        label = self.tools.annotate
        n_cells, n_shapes = len(self.viewer.cell_selection), len(label.selected_annotations())
        n_rulers = len(self.viewer.selected_rulers())
        if n_rulers:
            if n_cells or n_shapes:
                self._delete_shapes_and_cells(n_cells, n_shapes)
            parts = [self._n(n, what) for n, what in ((n_shapes, "shape"), (n_cells, "cell"),
                                                     (n_rulers, "measurement")) if n]
            what = " and ".join([", ".join(parts[:-1]), parts[-1]] if len(parts) > 1 else parts)
            self.viewer.delete_ruler(join=f"delete {what}" if len(parts) > 1 else None)
            self.notify(f"Deleted {what} (Ctrl+Z to undo)", 2500)
            return
        self._delete_shapes_and_cells(n_cells, n_shapes)

    def _delete_shapes_and_cells(self, n_cells, n_shapes):
        label = self.tools.annotate
        if n_cells and n_shapes:
            label.delete_selected_annotations()
            e = self.viewer.cells.edit(self.viewer.cell_selection, delete=True)
            if e is not None:
                self.annotation_doc(self.active).join_last(
                    f"delete {self._n(n_shapes)} and {self._n(n_cells, 'cell')}", e)
            self.viewer.set_cell_selection(None)
            self.notify(f"Deleted {self._n(n_shapes)} and {self._n(n_cells, 'cell')} (Ctrl+Z to undo)", 2500)
        elif n_cells:
            self.delete_cells()
        else:
            label.delete_selected_annotations()

    def merge_cells(self):
        """The selected cells become one dot, at their middle, of the class most of them have. One undo step."""
        v, slide = self.viewer, self.active
        cs, rows = v.cells, v.cell_selection
        if cs is None or len(rows) < 2 or slide is None:
            return None
        d = cs.data[rows]
        kinds, counts = np.unique(d["cls"], return_counts=True)
        k = int(kinds[np.argmax(counts)])
        of = d[d["cls"] == k]
        flags = np.bitwise_or.reduce(of["flags"])
        x, y, prob = float(d["x"].mean()), float(d["y"].mean()), int(of["prob"].max())
        gone = cs.edit(rows, delete=True)
        add = cs.add_cells([x], [y], k, prob, [flags])
        self.annotation_doc(slide).push_step(f"merge {len(rows):,} cells", cellmod.Steps([gone, add]))
        self.select_cells([len(cs) - 1])
        self.notify(f"Merged {len(rows):,} cells (Ctrl+Z to undo)", 2500)
        return len(cs) - 1

    def cell_menu_entries(self, at=None):
        cs, rows = self.viewer.cells, self.viewer.cell_selection
        n = len(rows)
        here = set(cs.data["cls"][rows].tolist())
        classes = [(("✓ " if here == {k} else "") + cs.class_name(k), lambda k=k: self.set_cells_class(k))
                   for k in (*((cellmod.UNASSIGNED,) if len(cs.rows_of_class(cellmod.UNASSIGNED)) else ()),
                             *cs.live_classes())]
        return [((self._cell_text(cs, int(rows[0])) if n == 1 else f"{n:,} cells selected"), None, False),
                None,
                ("Copy\tCtrl+C", self.copy_selection),
                ("Paste here\tCtrl+V", lambda: self.paste_shapes(at), bool(self._shape_clipboard or self._cell_clipboard)),
                ("Duplicate\tCtrl+D", self.duplicate_selection),
                (f"Merge {n:,} into one cell" if n > 1 else "Merge into one cell", self.merge_cells, n > 1),
                None,
                ("Move to class", classes),
                ("Select all cells", self.select_all_cells),
                ("Clear cell selection", lambda: self.select_cells([], "replace")),
                None,
                (("Delete cell" if n == 1 else f"Delete {n:,} cells") + "\tDel", self.delete_cells)]

    # ---------------------------------------------------------- slide library changes
    def _slides_removed(self, slides):
        """Slides went to the Trash or were deleted: close their tabs."""
        self.opener.forget(slides)
        for s in slides:
            if s in self.open_slides:
                self.close_slide(s)
        gone = {id(s) for s in slides}
        self.closed_stack = [s for s in self.closed_stack if id(s) not in gone]

    def _slides_deleted(self, slides):
        """Deleted for good: forget here what the library took out of the database."""
        left = self.library.all_slides() + self.library.trash["slides"]
        keys = {s.anno_key for s in slides} - {s.anno_key for s in left}
        names = {s.name for s in slides} - {s.name for s in left}
        for store in (self.run_store, self.slide_labels, self.align.store):
            if store is not None:
                store.forget(keys)
        if exports.LOG is not None and names:
            exports.LOG.forget(names)
        for s in slides:
            s.lib_deleted = True
            self.view_states.pop(id(s), None)
            self.cell_sets.pop(id(s), None)              # the library marked its cells deleted too
            doc = self.anno_docs.pop(id(s), None)
            if doc is not None:
                doc.dirty = False                        # nothing left to save
        self._anno_counts = None

    def _copy_annotations(self, pairs):
        """New copies of slides in the library: each gets its own copy of the original's annotations (as they
        are now, unsaved edits included), saved under the copy's own key."""
        for copy, orig in pairs:
            src = self.anno_docs.get(id(orig))
            try:
                if src is None:
                    src = self._store.load(orig.path, orig.mpp, orig.name, (orig.width, orig.height)
                                           if self._slide_read(orig) else (0, 0), key=getattr(orig, "anno_key", None))
                dst = self._store.load(copy.path, src.mpp, copy.name, src.size, key=copy.anno_key)
            except Exception as e:
                self.notify(f"Couldn't copy the annotations of {orig.name}: {e}", 8000)
                continue
            dst.layers = []
            for layer in src.layers:
                lay = anno.Layer(layer.name, layer.color, layer.shown)
                for a in layer.annos:
                    lay.annos.append(anno.Annotation(a.geom, a.kind))
                lay.changed()
                dst.layers.append(lay)
            dst.active = src.active
            self._copy_cells(orig, copy)
            dst.dirty = True
            dst._saved_layers, dst._saved_annos = {}, {}
            dst.listeners.append(self._doc_edited)
            self.anno_docs[id(copy)] = dst
            try:
                dst.save()
            except Exception as e:
                self.notify(f"Couldn't save the copied annotations: {e}", 8000)
        self._anno_counts = None
        self.slides.list.viewport().update()

    def _copy_cells(self, orig, copy):
        """A library copy gets its own copy of the original's cells (unsaved edits included)."""
        if self.cell_store is None:
            return
        try:
            cs = self.cell_set(orig)
            if cs is None:
                return
            self.cell_store.save(cs)                     # queued first, so the copy below sees the edits
            self.cell_store.copy(cs.id, copy.anno_key)
            self.cell_sets.pop(id(copy), None)
        except Exception as e:
            self.notify(f"Couldn't copy the cells of {orig.name}: {e}", 8000)

    def _slide_renamed(self, slide):
        tab = self.doc_tabs.get(id(slide))
        if tab is not None:
            tab.name = slide.name
            tab._refresh()                                  # its width and (shortened) text follow the new name
            tab.setToolTip(slide.name)
        if self.active is slide:
            self.st_slide.setText(self.slide_info(slide))
            self._set_title()

    def annotation_count(self, slide):
        """How many annotations a slide has: from its open document if it has one, else the database."""
        doc = self.anno_docs.get(id(slide))
        if doc is not None:
            return doc.count()
        if self._anno_counts is None:
            self._anno_counts = {}
            try:
                path = anno.database_path()
                if self._store is not None:
                    self._anno_counts = self._store.counts()
                elif path.exists():
                    ro = anno.AnnotationStore(path, readonly=True)
                    try:
                        self._anno_counts = ro.counts()
                    finally:
                        ro.close()
            except Exception:
                self._anno_counts = {}
        key = getattr(slide, "anno_key", None)
        if key is None:
            path = getattr(slide, "path", None)
            key = anno.AnnotationStore.slide_key(path) if path else None
        return self._anno_counts.get(key, 0) if key else 0

    def _show_doc(self, doc):
        self.tools.annotate.set_document(doc, slide_open=doc is not self._blank_doc)
        self.viewer.annotations.set_doc(doc if doc is not self._blank_doc else None)
        self.refresh_hud(("annotations",))

    def _doc_edited(self):
        self.viewer.annotations.update()
        if self.viewer.link is not None:
            self.viewer._update_panes()
        self._autosave.start()
        self.refresh_hud(("annotations",))
        host = getattr(self.tools.ai, "host", None)
        if host is not None:
            host.labels_edited()                       # while a model trains: corrections join it
            self.tools.ai.layers_changed()             # the layers a run can be limited to
        self.slides.list.viewport().update()          # the slide list shows annotation counts

    def save_annotations(self):
        """Queue every changed document for the database (shortly after each edit, and on quit). The
        writing happens on the store's own thread; a failed write is noticed by _check_saved."""
        st = self._store
        if st is not None and st.failed() is not None:
            self._check_saved()
        for doc in self.anno_docs.values():
            if doc.dirty and doc.store is not None:
                try:
                    doc.save()
                except Exception as e:
                    self.notify(f"Couldn't save annotations: {e}", 8000)
        if self.cell_store is not None:
            for cs in self.cell_sets.values():
                if cs is not None and (cs.dirty or cs.classes_dirty):
                    try:
                        self.cell_store.save(cs)
                    except Exception as e:
                        self.notify(f"Couldn't save cells: {e}", 8000)
        if st is not None:
            self._save_check.start()

    def _check_saved(self):
        """After a failed background write: put the documents back to what is on disk, say so, and send
        everything since then again."""
        st = self._store
        if st is None or st.failed() is None:
            return
        err = st.recover()
        self.notify(f"Couldn't save annotations ({err}); trying again", 8000)
        self._autosave.start()

    def _shape_drawn(self, geom, kind):
        label = self.tools.annotate
        doc = label.doc
        if doc is self._blank_doc:
            return
        made = not doc.layers
        layer = doc.layers[doc.active] if doc.layers else None
        if layer is not None and not layer.shown:     # drawing into a hidden layer shows it again
            layer.shown = True
        a = doc.add(geom, kind)                        # with no layer, this makes one (same undo step)
        if kind == "wand" and a is not None:
            self.viewer.last_wand = a                  # what the next stroke on it grows, or Alt + wand cuts
        if made:
            self.notify(f"Made a layer for it: {doc.layers[doc.active].name} (rename it in the Label tab)", 4000)
        return a

    def _shape_cut(self, geom):
        """Alt + a drawing tool: its shape is cut out of every shape of the active layer it overlaps (one undo
        step; a shape cut away completely goes)."""
        doc = self.tools.annotate.doc
        if doc is self._blank_doc or not doc.layers:
            return
        layer = doc.layers[doc.active]
        changed, removed = doc.cut(doc.active, geom, "cut")
        if not (changed or removed):
            self.notify(f"Nothing to cut: the shape doesn't overlap {layer.name}'s annotations", 3000)
        elif removed:
            self.notify(f"Cut {changed + removed} shape{'s' if changed + removed > 1 else ''}. Ctrl+Z undoes", 3000)

    def _shape_reshaped(self, li, a, geom):
        """Freehand from a shape's outline back to it: that stretch of outline redrawn (same shape and row, one
        undo step)."""
        doc = self.tools.annotate.doc
        if doc is self._blank_doc or li >= len(doc.layers) or not any(x is a for x in doc.layers[li].annos):
            return
        was_wand = (t := self.viewer.last_wand_target()) is not None and t[1] is a
        new = doc.edit_shapes(li, [a], lambda _g: geom, "reshape")
        if new and was_wand:
            self.viewer.last_wand = new[0]

    def _wand_shape(self, r):
        """A wand stroke's shape (see SlideViewer.wandShape). The first time (the quick edge) it goes in as an
        edit: a new shape, the last wand shape grown, or cut (Alt). The second time (the exact edge) the shape
        that edit made is given the exact outline in place: the same shape and row, the same undo step, the
        geometry the edit would have made with the exact edge. Skipped if the shape was changed in between."""
        doc = self.tools.annotate.doc
        if doc is self._blank_doc:
            return
        note = r["stroke"]
        if not r["final"] or "made" not in note:
            made = self._wand_edit(doc, r)
            if not r["final"]:
                note["made"] = made
            return
        made = note["made"]
        if made is None:                                # the quick edge made nothing to refine (cut it all)
            return
        layer, a, shown = made
        if a.geom is not shown:                         # changed since (moved, grown, merged): leave it
            return
        g = r["geom"]
        if r["op"] == "add":
            final = anno.polygonal(g)
        elif r["op"] == "grow":
            final = doc._clip(r["before"].union(g))
        else:
            final = doc._clip(r["before"].difference(g))
        if final.is_empty:
            return
        selected = any(x is shown for x in self.viewer.annotations.highlight)
        a.geom = final                                  # in place: undo still goes back to before the stroke
        if layer in doc.layers and any(x is a for x in layer.annos):
            doc.changed(layer)
            if selected:                                # (the table was rebuilt: it stays the active shape)
                self._select_wand(a)

    def _select_wand(self, a):
        """Select the wand's shape: it stays the active one, which the next press on it grows (see
        SlideViewer.active_wand)."""
        doc = self._doc()
        li = None if doc is None else next((k for k, l in enumerate(doc.layers) if any(x is a for x in l.annos)),
                                           None)
        if li is not None:
            self.tools.annotate.select_annotations([a], li)

    def _selection_to_wand(self, _geoms):
        """One shape selected (by any means, of any kind): it becomes the wand's active shape, which a wand
        stroke begun on it grows and Alt + wand cuts."""
        sel = self.tools.annotate.selected_annotations()
        if len(sel) == 1:
            self.viewer.last_wand = sel[0]

    def _wand_edit(self, doc, r):
        """Put a wand stroke's shape in as one undoable edit. Returns (layer, the shape made or changed, its
        geometry now) for refining it later, or None."""
        g, op = r["geom"], r["op"]
        target = r["target"]
        if op != "add":
            li, a = target
            if li >= len(doc.layers) or not any(x is a for x in doc.layers[li].annos):
                if op == "cut":                         # gone meanwhile (undone): nothing to cut
                    return None
                op = "add"                              # gone meanwhile: a new shape instead
        if op == "add":
            a = self._shape_drawn(g, "wand")
            if a is None:
                return None
            self._select_wand(a)
            return doc.layers[doc.active], a, a.geom
        layer = doc.layers[li]
        if op == "grow":
            new = doc.edit_shapes(li, [a], lambda geom: geom.union(g), "grow with the wand")
        else:
            rest = anno.polygonal(a.geom.difference(g))
            if rest.is_empty or rest.area < 1e-6 * max(a.geom.area, 1.0):
                doc.record("cut with the wand", [layer])
                layer.annos[:] = [x for x in layer.annos if x is not a]
                doc.changed(layer)                      # (Ctrl+Z brings it back as the active shape)
                self.notify("The whole shape was cut away (Ctrl+Z to undo)", 3000)
                return None
            new = doc.edit_shapes(li, [a], lambda geom: geom.difference(g), "cut with the wand")
        if not new:
            return None
        if new[0].kind in ("rectangle", "ellipse"):    # grown or cut by the wand, it is no longer one
            new[0].kind = "polygon"
        self.viewer.last_wand = new[0]
        self._select_wand(new[0])
        return layer, new[0], new[0].geom

    def undo(self):
        """Ctrl+Z: while drawing a polygon, take back its last corner (or drop a shape being dragged); otherwise
        undo the last thing done, whether an edit on the open slide or an action elsewhere (history.py)."""
        self.viewer.finish_cell_brush()
        sk = self.viewer._sketch
        if sk is not None:
            if sk["tool"] == "poly" and len(sk["pts"]) > 1:
                sk["pts"].pop()
                self.viewer.viewport().update()
            else:
                self.viewer.cancel_sketch()
            return
        doc = self.tools.annotate.doc
        doc = None if doc is self._blank_doc else doc
        here = doc._undo[-1] if doc is not None and doc._undo else None
        other = self.history.done[-1] if self.history.done else None
        if other is not None and (here is None or other.stamp > here.stamp):
            what = self._history_step(self.history.done, self.history.undone, "undo")
            if what:
                self.notify(f"Undid: {what}", 2500)
            return
        what = doc.undo() if here is not None else None
        self._reselect_wand()
        self.notify(f"Undid: {what}" if what else "Nothing to undo", 2000)

    def _history_step(self, src, dst, way):
        label = src[-1][0]
        try:
            history.History.run(src, dst)
        except Exception as e:
            sessionlog.log("error", f"{way} of {label!r}: {type(e).__name__}: {e}")
            self.notify(f"Couldn't {way}: {label}", 5000)
            return None
        sessionlog.log("edit", f"{way}: {label}")
        return label

    def redo(self):
        doc = self.tools.annotate.doc
        if self.viewer._sketch is not None:
            return
        doc = None if doc is self._blank_doc else doc
        here = doc._redo[-1] if doc is not None and doc._redo else None
        other = self.history.undone[-1] if self.history.undone else None
        here = here if history.can_redo(here) else None
        other = other if history.can_redo(other) else None
        if other is not None and (here is None or other.stamp > here.stamp):
            what = self._history_step(self.history.undone, self.history.done, "redo")
            if what:
                self.notify(f"Redid: {what}", 2500)
            return
        what = doc.redo() if here is not None else None
        self._reselect_wand()
        self.notify(f"Redid: {what}" if what else "Nothing to redo", 2000)

    def _reselect_wand(self):
        """After undo / redo with the wand: the wand shape as it is now stays the active one."""
        t = self.viewer.last_wand_target() if self.viewer._tool == "wand" else None
        if t is not None:
            self._select_wand(t[1])

    # ---------------------------------------------------------- selection (Select tool)
    OFFSET_PX = 2                 # Ctrl+= / Ctrl+-: each press moves the selected outlines this many screen px

    def _doc(self):
        doc = self.tools.annotate.doc
        return None if doc is self._blank_doc else doc

    def _pick_shape(self, x, y, tol, mods):
        """A click with the Select tool: select the active layer's shape there (the smallest, if shapes
        overlap; clicking the same spot again goes to the next one underneath). Shift adds, Ctrl toggles;
        empty space clears. It picks a shape of any shown layer, and that layer becomes the active one."""
        doc, label = self._doc(), self.tools.annotate
        plain = not mods & (Qt.ShiftModifier | Qt.ControlModifier)
        mode = "toggle" if mods & Qt.ControlModifier else "add" if mods & Qt.ShiftModifier else "replace"
        # a measurement: its label is on top of everything, its line under a cell's dot
        hit = self.viewer.ruler_at(x, y)
        if hit is not None and (hit[1] or self._cell_at(x, y) is None):
            r = hit[0]
            if plain:
                label.clear_annotation_selection()
                self.select_cells([], "replace")
            self.viewer.select_rulers([r], mode)
            self._picked_last = "rulers"
            um = doc.length_um(r) if doc is not None else None
            self.notify(f"Measurement: {ruler_tool.format_length(um, r.length)}", 2500)
            return
        if plain:
            self.viewer.clear_ruler_selection()
        c = self._cell_at(x, y)
        sel_cells = self.viewer.cell_selection
        again = plain and c is not None and len(sel_cells) == 1 and int(sel_cells[0]) == c
        if c is not None and not again:                   # a cell's dot is on top of the shapes
            self.select_cells([c], mode)
            if plain:
                label.clear_annotation_selection()
            self.notify(self._cell_text(self.viewer.cells, c), 2500)
            return
        if plain:
            self.select_cells([], "replace")             # a plain click elsewhere (or the same cell again)
        hits = doc.hit(x, y, tol) if doc is not None and doc.layers else []   # every shown layer, smallest first
        if not hits and self.review.pick_at(x, y, tol, mode):    # the Review tab open: a result's object
            if plain:
                label.clear_annotation_selection()
            return
        if doc is None or not doc.layers:
            return
        if not hits:
            sessionlog.log("select", f"nothing at ({x:,.0f}, {y:,.0f})")
            if plain:
                label.clear_annotation_selection()
            return
        sel = label.selected_annotations()
        li, a = hits[0]
        if not mods & (Qt.ShiftModifier | Qt.ControlModifier) and len(sel) == 1:
            ids = [id(h[1]) for h in hits]
            if id(sel[0]) in ids and len(hits) > 1:          # again on the same spot: the next shape under it
                li, a = hits[(ids.index(id(sel[0])) + 1) % len(hits)]
        sessionlog.log("select", f"{mode}: a {a.kind} in '{doc.layers[li].name}' at ({x:,.0f}, {y:,.0f})"
                                 + ("" if li == doc.active else f" (was in '{doc.layers[doc.active].name}')"))
        label.select_annotations([a], li, mode)

    def _lasso_select(self, loop, mods):
        """Lasso: select the active layer's shapes the loop touches: inside it, or partly (the loop
        doesn't have to go all the way round a shape). Shift adds to the selection, Ctrl takes them out
        of it. Like every tool on the right toolbar, it works in the active layer only."""
        doc, label, v = self._doc(), self.tools.annotate, self.viewer
        mode = "remove" if mods & Qt.ControlModifier else "add" if mods & Qt.ShiftModifier else "replace"
        # cells whose center is inside the loop (while cells are shown)
        cells = np.zeros(0, np.int64)
        if v.cells is not None and v.cells_shown:
            cells = v.cells.lasso(loop, v.cell_threshold)
            if len(cells) or mode == "replace":
                self.select_cells(cells, mode)
        rulers = v.rulers_in(loop)
        v.select_rulers(rulers, mode)
        if rulers and mode != "remove":
            self._picked_last = "rulers"
        layer = doc.layers[doc.active] if doc is not None and doc.layers else None
        caught = []
        if layer is not None and layer.shown and layer.annos:
            anno.shapely.prepare(loop)
            touched = anno.shapely.intersects(loop, anno.np.array([a.geom for a in layer.annos], dtype=object))
            caught = [a for a, ok in zip(layer.annos, touched) if ok]
        if not caught:
            if mode == "replace":
                label.clear_annotation_selection()
            picked = [self._n(n, what) for n, what in ((len(v.cell_selection) if len(cells) else 0, "cell"),
                                                      (len(v.selected_rulers()) if rulers else 0, "measurement")) if n]
            if picked:
                self.notify(f"{' and '.join(picked)} selected", 2500)
            elif layer is not None:
                self.notify("Nothing selected" + ("" if layer.shown else f" ({layer.name} is hidden)"), 2500)
            return
        label.select_annotations(caught, doc.active, mode)
        msg = f"{self._n(len(label.selected_annotations()))} selected in {layer.name}"
        if len(v.cell_selection):
            msg += f", and {self._n(len(v.cell_selection), 'cell')}"
        self.notify(msg, 2500)

    def _selection(self):
        """(document, active layer index, selected Annotation objects), or None when nothing is selected."""
        doc = self._doc()
        sel = self.tools.annotate.selected_annotations() if doc is not None else []
        return (doc, doc.active, sel) if sel else None

    @staticmethod
    def _n(k, what="annotation"):
        return f"{k} {what}{'s' if k != 1 else ''}"

    def _move_selection(self, dx, dy):
        """The Select tool dropped the selection (dx, dy) slide px away: shapes, measurements and cells, one step."""
        got = self._selection()
        rulers = self.viewer.selected_rulers()
        cs, rows = self.viewer.cells, self.viewer.cell_selection.copy()
        if cs is not None and len(rows) == 1 and got is None and not rulers:
            c, reach = cs.data[rows[0]], self._same_nucleus_px(cs)      # one dot: not onto another
            x, y = float(c["x"]), float(c["y"])
            there = cs.nearest(x + dx, y + dy, reach, skip=int(rows[0]))
            if there is not None:
                before = cs.nearest(x, y, reach, skip=int(rows[0]))      # (already that close: away is fine)
                if before is None or there[1] < before[1]:
                    self.notify("There's already a cell there", 2500)
                    return
        if got is not None:
            doc, li, sel = got
            new = doc.edit_shapes(li, sel, lambda g: anno.affinity.translate(g, dx, dy), f"move {self._n(len(sel))}")
        if rulers:
            join = None if got is None else (f"move {self._n(len(got[2]))} and "
                                             f"{self._n(len(rulers), 'measurement')}")
            self.viewer.move_rulers(rulers, dx, dy, join)
        if cs is not None and len(rows):
            step, moved = cs.move_cells(rows, dx, dy)
            doc = self.annotation_doc(self.active)
            parts = [self._n(n, what) for n, what in ((len(got[2]) if got is not None else 0, "annotation"),
                                                      (len(rulers), "measurement"), (len(rows), "cell")) if n]
            what = " and ".join([", ".join(parts[:-1]), parts[-1]] if len(parts) > 1 else parts)
            (doc.join_last if len(parts) > 1 else doc.push_step)(f"move {what}", step)
            self.select_cells(moved)
        if got is not None:                  # after the measurements: their change redraws the list
            self.tools.annotate.select_annotations(new, li)

    def resize_selection(self, sign):
        """Expand (sign +1, Ctrl+=) or contract (-1, Ctrl+-) the selected shapes: every outline moves OFFSET_PX
        screen pixels outward or inward (a dilation / erosion), so a shape keeps following the edge it was
        drawn along. Presses in a row are one undo step, worked out from the shapes before the first press."""
        got = self._selection()
        if got is None:
            self.notify("Select shapes first", 2500)
            return
        doc, li, sel = got
        scale = max(1e-9, self.viewer.transform().m11())          # screen pixels per slide pixel
        d = math.copysign(self.OFFSET_PX / scale, sign)
        what = "expand" if sign > 0 else "contract"
        new, total = doc.offset_shapes(li, sel, d, f"{what} {self._n(len(sel))}", tol=0.25 / scale)
        if new is None:
            self.notify(f"Can't contract further: {'it' if len(sel) == 1 else 'a shape'} would disappear", 2500)
            return
        self.tools.annotate.select_annotations(new, li)
        mpp = doc.mpp
        amount = f"{abs(total) * mpp:.1f} µm" if mpp else f"{abs(total):.0f} px"
        net = "expanded" if total > 1e-9 else "contracted" if total < -1e-9 else "back to the original"
        self.notify(f"{self._n(len(new)).capitalize()} {net}" + ("" if abs(total) <= 1e-9 else f" by {amount}"),
                    1500)

    def copy_selection(self, quiet=False):
        """Ctrl+C: keep the selected shapes for pasting (also put on the system clipboard as GeoJSON, which
        QuPath and GIS tools can paste)."""
        got = self._selection()
        cells = self._copied_cells()
        if got is None and cells is None:
            return False
        sel = got[2] if got is not None else []
        self._shape_clipboard = [(a.geom, a.kind) for a in sel]
        self._cell_clipboard = cells
        if not sel:
            if not quiet:
                self.notify(f"Copied {self._what(0, len(cells['x']))}", 2000)
            return True
        try:
            import json
            ox, oy = self.annotation_doc(self.active).origin if self.active is not None else (0, 0)
            feats = [{"type": "Feature", "geometry": anno.mapping(anno.moved(a.geom, -ox, -oy)),
                      "properties": {"objectType": "annotation", "kind": a.kind}}
                     for a in sel]
            QApplication.clipboard().setText(json.dumps({"type": "FeatureCollection", "features": feats}))
        except Exception:
            pass
        if not quiet:
            self.notify(f"Copied {self._what(len(sel), len(cells['x']) if cells else 0)}", 2000)
        return True

    def _what(self, shapes, cells):
        return " and ".join(([self._n(shapes)] if shapes else []) + ([self._n(cells, "cell")] if cells else []))

    def _copied_cells(self):
        """The selected cells, to paste here or on another slide (classes by name), or None."""
        cs, rows = self.viewer.cells, self.viewer.cell_selection
        if cs is None or not len(rows):
            return None
        d = cs.data[rows]
        return {"x": d["x"].astype(np.float64), "y": d["y"].astype(np.float64), "prob": d["prob"].copy(),
                "flags": d["flags"].copy(), "names": [cs.class_name(int(k)) for k in d["cls"]]}

    def _add_cells(self, slide, c, dx, dy):
        """Copied cells onto `slide`, moved by (dx, dy): their classes matched by name, Unassigned where the slide
        has no class of that name. Returns (the undo step, their rows), already applied."""
        cs = self.cell_set(slide)
        if cs is None:
            cs = self._empty_cell_set(slide)
        by = {cs.classes[k][0].casefold(): k for k in cs.live_classes()}
        k = np.array([by.get(n.casefold(), cellmod.UNASSIGNED) for n in c["names"]])
        flags = np.where(k == cellmod.UNASSIGNED, 0, c["flags"])
        n0 = len(cs)
        step = cs.add_cells(c["x"] + dx, c["y"] + dy, k, c["prob"], flags)
        self.overlay_buttons["detections"].setChecked(True)
        return step, np.arange(n0, len(cs))

    def cut_selection(self):
        if self.copy_selection(quiet=True):
            what = self._what(len(self._shape_clipboard), len(self._cell_clipboard["x"]) if self._cell_clipboard else 0)
            self.delete_selection()
            self.notify(f"Cut {what} (Ctrl+V pastes, Ctrl+Z undoes)", 2500)

    def paste_shapes(self, at=None):
        """Ctrl+V: the copied shapes into the active layer, centered on `at` (slide px), else on the
        pointer when it is over the slide, else where they were. They come in selected."""
        doc = self._doc()
        cells = self._cell_clipboard
        shapes = self._shape_clipboard if doc is not None and doc.layers else []
        if doc is None or self.active is None or not (shapes or cells):
            if doc is not None and not (self._shape_clipboard or cells):
                self.notify("Nothing copied yet (select something, then Ctrl+C)", 2500)
            return []
        if at is None:
            vp = self.viewer.viewport()
            local = vp.mapFromGlobal(QCursor.pos())
            if vp.rect().contains(local):
                p = self.viewer._to_scene(QPointF(local))
                at = (p.x(), p.y())
        dx = dy = 0.0
        if at is not None:
            boxes = [g.bounds for g, _k in shapes]
            if cells:
                boxes.append((cells["x"].min(), cells["y"].min(), cells["x"].max(), cells["y"].max()))
            b = np.array(boxes)
            dx = at[0] - (b[:, 0].min() + b[:, 2].max()) / 2
            dy = at[1] - (b[:, 1].min() + b[:, 3].max()) / 2
            shapes = [(anno.affinity.translate(g, dx, dy), k) for g, k in shapes]
        return self._put_copies("paste", doc, doc.active, shapes, cells, dx, dy)

    def _put_copies(self, verb, doc, li, shapes, cells, dx, dy):
        """Shapes (already in place) and copied cells (moved by dx, dy) onto the slide as one undo step, selected.
        Returns the new shapes."""
        n_cells = len(cells["x"]) if cells else 0
        label = f"{verb} {self._what(len(shapes), n_cells)}"
        new = doc.add_shapes(li, shapes, label) if shapes else []
        rows = None
        if n_cells:
            step, rows = self._add_cells(self.active, cells, dx, dy)
            (doc.join_last if new else doc.push_step)(label, step)
        if new:
            self.tools.annotate.select_annotations(new, li)
        else:
            self.tools.annotate.clear_annotation_selection()
        if rows is not None:
            self.select_cells(rows)
        self.notify(f"{'Pasted' if verb == 'paste' else 'Duplicated'} {self._what(len(new), n_cells)}", 2000)
        return new

    def duplicate_selection(self):
        """Ctrl+D: copies of the selected shapes, a little down and to the right, selected."""
        got = self._selection()
        cells = self._copied_cells()
        doc = self._doc()
        if doc is None or (got is None and cells is None):
            return []
        li, sel = (got[1], got[2]) if got is not None else (doc.active, [])
        d = 24 / max(1e-9, self.viewer.transform().m11())     # 24 screen px
        return self._put_copies("duplicate", doc, li, [(anno.affinity.translate(a.geom, d, d), a.kind) for a in sel],
                                cells, d, d)

    def shape_menu_entries(self, x, y):
        """Right-click menu for the Select tool, at slide point (x, y)."""
        label = self.tools.annotate
        sel = label.selected_annotations()
        can_paste = bool(self._shape_clipboard or self._cell_clipboard)
        paste = ("Paste here\tCtrl+V", lambda: self.paste_shapes((x, y)), can_paste)
        if not sel:
            doc = self._doc()
            layer = doc.layers[doc.active] if doc is not None and doc.layers else None
            return [paste,
                    (f"Select all in {layer.name}" if layer else "Select all", lambda: label.table.selectAll(),
                     bool(layer and layer.annos))]
        one = len(sel) == 1
        rest = label.anno_menu_entries()        # zoom to, move to layer, merge, delete
        zoom, move, delete = rest[0], rest[2], rest[-1]
        return [("Cut\tCtrl+X", self.cut_selection),
                ("Copy\tCtrl+C", self.copy_selection),
                paste,
                ("Duplicate\tCtrl+D", self.duplicate_selection),
                None,
                ("Expand\tCtrl+=", lambda: self.resize_selection(1)),
                ("Contract\tCtrl+-", lambda: self.resize_selection(-1)),
                None,
                move,
                label.merge_entry(),
                zoom,
                ("Copy to aligned slides", lambda: self.copy_to_aligned(
                    self.active, [(self._doc().layers[self._doc().active], a) for a in sel]),
                 self._aligned_with(self.active) is not None),
                None,
                (("Delete" if one else f"Delete {len(sel)} annotations") + "\tDel", delete[1])]

    def _item_menu(self, x, y, tol, global_pos):
        """Right-click with any other tool: the same menu, when there is a dot or a shape under the pointer."""
        doc = self._doc()
        if doc is None:
            return
        shapes = self.viewer.annotations.isVisible() and doc.layers and doc.hit(x, y, tol)
        if self._cell_at(x, y) is None and not shapes:
            return
        self._shape_menu(x, y, tol, global_pos)

    def _shape_menu(self, x, y, tol, global_pos):
        """Right-click with the Select tool: on a shape that isn't selected, select it first."""
        doc = self._doc()
        if doc is None:
            return
        label = self.tools.annotate
        c = self._cell_at(x, y)
        if c is not None and c not in set(self.viewer.cell_selection.tolist()):
            self.select_cells([c])
            label.clear_annotation_selection()
        if c is not None or (len(self.viewer.cell_selection) and not label.selected_annotations()):
            if len(self.viewer.cell_selection):
                widgets._menu(self.viewer, self.cell_menu_entries((x, y)), self.notify).exec(global_pos)
                return
        hits = doc.hit(x, y, tol) if doc.layers else []      # any shown layer, as a click picks
        sel = {id(a) for a in label.selected_annotations()}
        if hits and not any(id(a) in sel for _li, a in hits):
            label.select_annotations([hits[0][1]], hits[0][0])
        widgets._menu(self.viewer, self.shape_menu_entries(x, y), self.notify).exec(global_pos)

    def _zoom_to_shape(self, geom):
        x0, y0, x1, y1 = geom.bounds
        r = QRectF(x0, y0, x1 - x0, y1 - y0)
        m = max(r.width(), r.height()) * 0.15 + 1
        if self.viewer.zoom_lock is not None:          # the Live Preview holds the zoom: just go there
            self.viewer.centerOn(r.center())
            return
        self.viewer.zoom_to_rect(r.adjusted(-m, -m, m, m))

    @staticmethod
    def slide_info(slide):
        """Bottom-row summary: name, scanner (or stain), pixel size, scan magnification (only when the file
        records it) and size in pixels."""
        kind = slide.stain
        if slide.is_real and slide.format not in slide.stain:
            kind = f"{slide.stain} {slide.format}"          # e.g. "Aperio SVS"
        parts = [slide.name, kind]
        parts.append(f"{slide.mpp:.3f} µm/px" if slide.mpp else "pixel size unknown")
        if slide.is_real:
            mag = slide.magnification_text() if hasattr(slide, "magnification_text") else f"{slide.base_mag:g}×"
            if mag:
                parts.append(mag)
            parts.append(f"{slide.width:,} × {slide.height:,} px")
        return "     ".join(parts)

    def _refresh_tabs(self):
        """The active tab is shaded; every other tab ends in a divider unless the next tab is the active one."""
        for i, s in enumerate(self.open_slides):
            tab = self.doc_tabs[id(s)]
            tab.set_active(s is self.active)
            nxt = self.open_slides[i + 1] if i + 1 < len(self.open_slides) else None
            tab.divider = nxt is not self.active
            tab.update()
        if self.active is not None:
            self.tab_strip.show_tab(self.doc_tabs.get(id(self.active)))

    def close_slide(self, slide=None):
        """Close a slide's tab (the active one by default)."""
        slide = slide or self.active
        if slide is None or not any(s is slide for s in self.open_slides):
            return
        g = self._link_of(slide)
        if g is not None:                        # side by side: the others stay, without it
            if slide is self.active and len(g.slides) > 1:
                k = g.index(slide)
                self.activate(g.slides[k + 1 if k + 1 < len(g.slides) else k - 1])
            g.remove(slide)
            if len(g.slides) < 2:
                self._unlink(g)
            elif self.viewer.link is g:
                self.viewer.set_link(g)
        i = self.open_slides.index(slide)
        sessionlog.log("slide", f"closed: {slide.name}")
        self.open_slides.remove(slide)
        self.closed_stack.append(slide)          # for "Reopen closed slide"
        if getattr(slide, "is_real", False):
            wsi.TILES.unpin(slide)               # its coarse levels may leave memory now
        self.doc_tabs.pop(id(slide)).deleteLater()
        self.view_states.pop(id(slide), None)
        self._refresh_tabs()
        if slide is self.active:
            self.active = None
            if self.open_slides:   # show the neighboring tab
                self.activate(self.open_slides[min(i, len(self.open_slides) - 1)])
            else:
                self._show_empty()

    def _show_empty(self):
        """No slide open: the viewer's empty state, nothing in the Label tab, blank status bar."""
        self.viewer.unload()
        self._show_doc(self._blank_doc)
        self._show_cells(None)
        self._set_open_state(False)
        self.st_slide.setText("")
        self.st_x.setText("")
        self.st_y.setText("")
        self.slides.mark_open(None)
        self._refresh_icc()
        self._refresh_levels()
        self._refresh_live()
        self._set_title()
        self.viewer.set_result(None)
        self.review.refresh()

    def tab_menu_entries(self, slide):
        """Right-click menu for a slide tab."""
        i = self.open_slides.index(slide)
        others = [s for s in self.open_slides if s is not slide]
        right = self.open_slides[i + 1:]
        g = self._link_of(slide)
        side = [("End side by side", lambda: self._unlink(g)), None] if g is not None else []
        return side + [("Close", lambda: self.close_slide(slide)),
                ("Close others", lambda: [self.close_slide(s) for s in others], bool(others)),
                ("Close tabs to the right", lambda: [self.close_slide(s) for s in right], bool(right)),
                ("Close all", lambda: [self.close_slide(s) for s in list(self.open_slides)]),
                None,
                ("Reopen closed slide", self.reopen_closed, bool(self.closed_stack)),
                None,
                ("Show in database", lambda: self.reveal_in_database(slide)),
                ("Copy slide name", lambda: QApplication.clipboard().setText(slide.name))]

    def _tab_menu(self, slide, tab, pos):
        widgets._menu(tab, self.tab_menu_entries(slide), self.notify).exec(tab.mapToGlobal(pos))

    # ---------------------------------------------------------- registered slides side by side (linked.py)
    def _link_of(self, slide):
        """The registered slides open side by side that `slide` is one of, or None."""
        for g in self.links:
            if g.index(slide) is not None:
                return g
        return None

    def _slide_for(self, info):
        """The slide object for an alignment's slide ({key, name, path}): the open or library one, else read from
        its file; None if it's gone."""
        key, path = info.get("key"), str(info.get("path", ""))
        pool = list(self.open_slides) + list(self._library_slides())
        for s in pool:
            if key and getattr(s, "anno_key", None) == key:
                return s
        for s in pool:
            if path and str(getattr(s, "path", "")) == path:
                return s
        if path and Path(path).exists():
            return wsi.RealSlide(path)
        return None

    def open_registered(self, slide=None, a=None):
        """Open Registered slides: the slides of an alignment (the newest `slide` is in, or `a`) side by side in one
        tab, locked together; `slide` in the active pane (the reference without one)."""
        store = self.align.store
        if a is None:
            found = store.for_slide(align.slide_key(slide)) if (store is not None and slide is not None) else []
            if not found:
                self.notify("Can't open: this slide isn't aligned")
                return
            a = found[0]
        if not (self.viewer.gpu is not None and self.viewer.gpu.ok is not False):
            self.notify("Side by side needs GPU drawing, which isn't working here")
            return
        g = next((g for g in self.links if g.id == a["id"]), None)
        if g is not None:                           # already open: show it
            self.live_preview.setChecked(False)
            self.activate(slide if slide is not None and g.index(slide) is not None else g.slides[g.active])
            return True
        members = [self._slide_for(info) for info in a["slides"]]
        missing = [info["name"] for info, s in zip(a["slides"], members) if s is None]
        if missing:
            self.notify(f"Can't open: {', '.join(missing)} not found", 8000)
            return
        data = store.data(a["id"])
        if not data or "g1_to_ref" not in data:
            self.notify("Can't open: this alignment has no point mapping", 8000)
            return
        for s in members:
            try:
                s.open()
                if s.error:
                    raise RuntimeError(s.error)
            except Exception as e:
                self.notify(f"Can't open {s.name}: {e}", 8000)
                return
        for s in members:                           # in another side by side: that one ends
            g0 = self._link_of(s)
            if g0 is not None:
                self._unlink(g0, show=False)
        opened = [k for k, o in enumerate(self.open_slides) if any(o is s for s in members)]
        pos = (max(opened) + 1) if opened else len(self.open_slides)
        for s in members:                           # a tab for each slide not open yet, after those that are
            if not any(o is s for o in self.open_slides):
                self._add_tab(s, pos)
                pos += 1
        g = linked.LinkGroup(a, data, members)
        for member in members:
            self.annotation_doc(member)
        k = g.index(slide) if slide is not None else None
        g.active = k if k is not None else 0
        self.links.append(g)
        icc = self.viewer.tile_item.icc
        for s in members:
            wsi.THUMBS.request(s, prewarm=True)
            wsi.TILES.pin_levels(s, icc and s.has_icc())
        sessionlog.log("slide", f"registered slides opened: alignment {a['id']}, "
                                f"{', '.join(s.name for s in members)}; active {members[g.active].name}")
        self.live_preview.setChecked(False)
        self.activate(members[g.active], force=True)
        return True

    def _unlink(self, g, show=True):
        """End side by side: its slides stay open, each in its own tab, one at a time again."""
        if g not in self.links:
            return
        self.links.remove(g)
        sessionlog.log("slide", f"side by side ended: alignment {g.id}")
        if self.active is not None and g.index(self.active) is not None:
            self.viewer.set_link(None)
            if show:
                self.activate(self.active, force=True)

    # ---------------------------------------------------------- annotations onto aligned slides
    def _aligned_with(self, slide):
        """The newest finished alignment `slide` is in (with a point mapping), or None."""
        store = self.align.store
        if slide is None or store is None:
            return None
        found = store.for_slide(align.slide_key(slide))
        return found[0] if found else None

    def aligned_mapper(self, src, dest):
        """f(shape) -> the shape on `dest`, through the newest alignment both slides are in; None if there is none."""
        store = self.align.store
        if store is None:
            return None
        for a in store.for_slide(align.slide_key(src)):
            i, j = align.index_of(a, src), align.index_of(a, dest)
            if j is None or i is None or i == j:
                continue
            data = store.data(a["id"])
            if data and "g1_to_ref" in data:
                pm = align.PointMap(data)
                return lambda g: pm.map_shape(i, j, g)
        return None

    def copy_to_aligned(self, slide, items):
        """Copy shapes of `slide` ([(its layer, Annotation)]) onto the other slides of its newest alignment, mapped
        through the alignment so they land on the same tissue. On each slide they go into the layer of the same name
        (made if missing, in the same color), as one undo step there. Returns how many slides got shapes."""
        a = self._aligned_with(slide)
        if a is None or not items:
            if a is None:
                self.notify("Not aligned with another slide")
            return 0
        data = self.align.store.data(a["id"])
        i = align.index_of(a, slide)
        if not data or "g1_to_ref" not in data or i is None:
            self.notify("Can't copy: this alignment has no point mapping", 8000)
            return 0
        import shapely
        pm = align.PointMap(data)
        done, missing, temp = [], [], []
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            for j, info in enumerate(a["slides"]):
                if j == i:
                    continue
                dest = self._slide_for(info)
                try:
                    if dest is not None:
                        dest.open()
                except Exception:
                    dest = None
                if dest is None or dest.error:
                    missing.append(info["name"])
                    continue
                frame = shapely.box(0, 0, dest.width, dest.height)
                mapped = []
                for lay, x in items:
                    g = anno.polygonal(pm.map_shape(i, j, x.geom).intersection(frame))
                    if not g.is_empty:              # a rectangle or oval is turned and bent there: a polygon
                        kind = "polygon" if x.kind in ("rectangle", "ellipse") else x.kind
                        mapped.append((lay, anno.Annotation(g, kind)))
                if not mapped:
                    continue
                doc = self.annotation_doc(dest)
                doc.record(f"copy from {slide.name} (aligned)")
                for lay, an in mapped:
                    dst = next((l for l in doc.layers if l.name.casefold() == lay.name.casefold()), None)
                    if dst is None:
                        dst = anno.Layer(lay.name, lay.color, True)
                        doc.layers.append(dst)
                    dst.annos.append(an)
                    dst.changed()
                doc.changed()
                done.append(dest.name)
                if not any(s is dest for s in (*self.open_slides, *self._library_slides())):
                    temp.append(dest)                   # read from its file just now: its document isn't kept
        finally:
            QApplication.restoreOverrideCursor()
        if temp:
            self.save_annotations()
            for s in temp:
                self.anno_docs.pop(id(s), None)
        n = len(items)
        sessionlog.log("annos", f"copied {n} shape{'s' if n != 1 else ''} from {slide.name} to aligned slides "
                                f"{', '.join(done) or '(none)'} (alignment {a['id']})"
                                + (f"; not found: {', '.join(missing)}" if missing else ""))
        if done:
            self.notify(f"Copied {n} shape{'s' if n != 1 else ''} to {', '.join(done)}"
                        + (f", {', '.join(missing)} not found" if missing else ""))
        else:
            self.notify("Nothing copied: " + (f"{', '.join(missing)} not found" if missing else
                                              "the shapes fall outside the other slides"), 8000)
        return len(done)

    def reopen_closed(self):
        while self.closed_stack:
            s = self.closed_stack.pop()
            if getattr(s, "trashed", None) or getattr(s, "lib_deleted", False):
                continue                                 # in the Trash or deleted since
            if s not in self.open_slides:
                self.open_slide(s)
                return

    def reveal_in_database(self, slide):
        """Select the folder that holds the slide, then the slide itself."""
        def find(nodes, path):
            for nd in nodes:
                if slide in nd.get("slides", []):
                    return path + [nd["name"]]
                hit = find(nd.get("children", []), path + [nd["name"]])
                if hit:
                    return hit
            return None
        path = find(DATABASE, [])
        if path:
            self.slides.clear_search()           # a search could be hiding it
            self.slides.select_folder(path)
            self.slides.list.clearSelection()
            self.slides.mark_open(slide)

    def _set_open_state(self, is_open):
        was_open = not self.doc_empty.isVisible()
        self.doc_empty.setVisible(not is_open)
        ex = getattr(getattr(self, "tools", None), "explore", None)
        if not is_open and ex is not None:
            ex.refresh()                            # no slide: Explore's Run buttons grayed out
        show = is_open and self.toolbars_shown()
        for bar in self.huds:
            bar.setVisible(show)
            if show and not was_open and self.isVisible():
                motion.fade_in(bar)
        if is_open:
            self._hud_placer.place()

    # ---------------------------------------------------------- preferences
    def apply_viewer_prefs(self, prefs):
        """Tile memory, reduced detail while moving, prefetching ahead (see dialogs.PreferencesDialog)."""
        mb = prefs["tile_cache_mb"]
        wsi.TILES.cap = mb * 1024 * 1024 if mb else wsi._cache_bytes()
        self.viewer.tile_item.reduce_while_moving = prefs["reduce_while_moving"]
        self.viewer.tile_item.prefetch_ahead = prefs["prefetch_ahead"]

    def preferences(self):
        prefs = dialogs.viewer_prefs()
        dlg = dialogs.PreferencesDialog(prefs, wsi._cache_bytes() // 2 ** 20, self,
                                        gpu=self.viewer.gpu is not None)
        if dlg.exec():
            prefs = dlg.values()
            dialogs.save_viewer_prefs(prefs)
            self.apply_viewer_prefs(prefs)
            self.notify("Preferences saved")

    def _toggle_minimap(self, on):
        self.viewer.set_overview_visible(on)
        if getattr(self, "overview_action", None) is not None:
            self.overview_action.setChecked(on)

    def _zoom_locked(self, locked):
        """The Live Preview holds the zoom at the model's resolution: the zoom controls are grayed out meanwhile
        (and Zoom to region, if it was the tool, goes back to Pan)."""
        for w in self.zoom_controls:
            w.setEnabled(not locked)
            tip = w.property("freeTip")
            if tip is None:
                w.setProperty("freeTip", w.toolTip())
                tip = w.toolTip()
            w.setToolTip(f"{tip.splitlines()[0]}\nLocked by the Live Preview" if locked else tip)
        if locked and self.viewer._tool == "zoombox":
            pan = next(b for b in self.tool_buttons if b.toolTip().startswith("Pan"))
            self._select_tool("pan", pan)
        sessionlog.log("preview", "zoom locked" if locked else "zoom free again")

    # ---------------------------------------------------------- left toolbar: grayed out with nothing to show
    LIVE_TIP = "Live Preview (Ctrl+L)\nThe model under a box"

    def _set_available(self, key, ok, why=""):
        """A left-toolbar toggle with something to show (or not: grayed out, clicks do nothing, its tooltip says
        why). It keeps its on / off state, so it is as it was once there is something to show again."""
        a = self._hud_avail[key]
        state = (ok, why)
        if a["state"] == state:
            return
        a["state"] = state
        b = a["button"]
        b.set_inert(not ok)
        b.setIcon(a["icons"][0 if ok else 1])
        b.setToolTip(a["tip"] if ok else f"{a['tip'].splitlines()[0]}\n{why}")
        b.setProperty("unavailable", not ok)
        b.style().unpolish(b)
        b.style().polish(b)

    def refresh_hud(self, which=("annotations", "detections", "tissue", "live")):
        """Gray out the left toolbar's toggles that have nothing to show on the open slide (no annotations,
        no cells, no analysis results; the Live Preview without a model in the Train tab)."""
        if not getattr(self, "_hud_avail", None) or not hasattr(self, "active"):    # (still being built)
            return
        s = self.active
        if "annotations" in which:
            doc = self.anno_docs.get(id(s)) if s is not None else None
            self._set_available("annotations", doc is not None and any(l.annos for l in doc.layers),
                                "None on this slide")
        if "detections" in which:
            cs = self.cell_sets.get(id(s)) if s is not None else None
            ok = cs is not None and len(cs) > 0 and bool(((cs.data["flags"] & cellmod.DELETED) == 0).any())
            self._set_available("detections", ok, "None on this slide")
        if "tissue" in which:
            self._set_available("tissue", s is not None and self.viewer.result is not None,
                                "None on this slide")
        if "live" in which:
            self._refresh_live()

    def _refresh_live(self):
        """The Live Preview needs a model open in the Train tab (and a slide); closing the model closes the box."""
        if not getattr(self, "_hud_avail", None):
            return
        tab = getattr(getattr(self, "tools", None), "ai", None)
        m = tab.model if tab is not None else None
        if m is None and self.live_preview.isChecked():
            self.live_preview.setChecked(False)
        ok = m is not None and getattr(self, "active", None) is not None
        why = "Open a model (Train tab)" if m is None else "Open a slide first"
        self.live_preview.setEnabled(ok)
        self._set_available("live", ok, why)
        if tab is not None:
            tab.set_preview_state(self.live_preview.isChecked(), ok, why)

    def _show_mag(self):
        if not self.zoom_readout.hasFocus():
            self.zoom_readout.setText(f"{self.viewer.magnification():.1f}×")

    def _apply_typed_mag(self):
        text = self.zoom_readout.text().lower().replace("×", "").replace("x", "").strip()
        try:
            mag = float(text)
        except ValueError:
            mag = None
        self.zoom_readout.clearFocus()
        if mag and mag > 0:
            self.viewer.zoom_to_mag(mag)
        self._show_mag()

    def _about(self):
        dialogs.AboutDialog(self).exec()


def nuclei_ready(m):
    """Whether a nucleus model's detector is on this computer."""
    from . import nuclei
    return nuclei.available(m.get("detector") or nuclei.DEFAULT) is not None


def run(argv=None, app=None, progress=None):
    """The window and the event loop. `app` and `progress` come from startup.main (the loading screen);
    without them the QApplication is made here."""
    argv = argv if argv is not None else sys.argv
    if app is None:
        from .startup import make_app
        app = make_app(argv)
    app.aboutToQuit.connect(wsi.shutdown)          # no tile reads left running after the window closes
    MainThreadGC.install(app)                      # (before any worker thread: collection stays on this thread)
    from .wand_tool import _wand_warm_up
    _wand_warm_up()                                # the wand's code loads while the window is built
    if progress is not None:
        progress.stage("window")
    win = MainWindow()
    if "--demo" in argv:
        from .demo import Demo
        win.demo = Demo(win)
    if "--screenshots" in argv:
        win.viewer.animate = False
    dialogs.dark_title_bar(win)
    if progress is not None:
        progress.stage("show")
    win.showMaximized()
    win.gc_guard.settle()
    if progress is not None:
        progress.finish()

    if "--screenshots" in argv:
        out = Path(argv[argv.index("--screenshots") + 1])
        out.mkdir(parents=True, exist_ok=True)
        tabs = win.tools.tabs
        centre = lambda: win.live_preview.setChecked(True)   # Live Preview on
        # real slides from data/sample-slides (DIVA starts with none open)
        samples = next((n for n in DATABASE if n["name"] == "Sample slides"), None)
        groups = {c["name"]: c["slides"] for c in samples["children"]} if samples else {}

        def real(group, name, mag=None):
            sl = next((x for x in groups.get(group, []) if x.name == name), None)
            if sl is None:
                return
            win.slides.select_folder(["Sample slides", group])
            win.open_slide(sl)
            tabs.setCurrentIndex(0)
            if mag:
                win.viewer.zoom_to_mag(mag)

        def region():
            s = win.viewer.slide
            if s is not None:
                win.viewer.zoom_to_rect(QRectF(s.width * 0.4, s.height * 0.4, s.width * 0.15, s.height * 0.1))
            setattr(win.viewer, "minimap_w", 330)
            win.viewer.overviewChanged.emit()

        steps = [("0_start_no_slide", lambda: None),
                 ("1_label", lambda: (real("SVS", "CMU-1.svs"), tabs.setCurrentIndex(0), win.viewer.fit())),
                 ("2_train", lambda: (tabs.setCurrentIndex(1), win.viewer.zoom_to_mag(3))),
                 ("3_review", lambda: (tabs.setCurrentWidget(win.tools.results), win.viewer.zoom_to_mag(14), centre())),
                 ("4_explore", lambda: (tabs.setCurrentWidget(win.tools.explore), win.viewer.fit())),
                 ("6_typed_mag_12_5", lambda: (tabs.setCurrentWidget(win.tools.results), win.zoom_readout.setText("12.5"),
                                              win._apply_typed_mag(), centre())),
                 ("7_zoom_region_big_overview", lambda: (region(), win.viewer.set_layer("tuning", False),
                                                         win.viewer.tuningClosed.emit())),
                 ("11_real_dicom_20x", lambda: real("DICOM WSI", "3DHISTECH-1", 20)),
                 ("12_real_ome_tiff_fit", lambda: real("OME-TIFF", "Leica-1.ome.tiff")),
                 ("8_no_slide_open", lambda: [win.close_slide(s) for s in list(win.open_slides)])]

        def shoot(i=0):
            if i > 0:
                win.grab().save(str(out / f"{steps[i - 1][0]}.png"))
            if i == len(steps):
                app.quit()
                return
            steps[i][1]()
            QTimer.singleShot(400, lambda: settle_then(i + 1))

        def settle_then(i, tries=0):
            """Wait for background tiles to load before the next grab."""
            if wsi.TILES.pending and tries < 60:
                QTimer.singleShot(100, lambda: settle_then(i, tries + 1))
            else:
                QTimer.singleShot(150, lambda: shoot(i))

        QTimer.singleShot(900, shoot)
    return app.exec()
