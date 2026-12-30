"""The Train tab: tissue models, their classes and slides, training and the Live Preview controls."""


import sys
import numpy as np

from PySide6.QtCore import QPoint, QSize, QTimer, Qt, Signal
from PySide6.QtGui import QColor, QKeySequence, QPainter, QShortcut
from PySide6.QtWidgets import (QAbstractItemView, QButtonGroup, QCheckBox, QDialog, QHBoxLayout, QHeaderView, QLineEdit,
                               QMenu, QProgressBar, QPushButton, QRadioButton, QScrollArea, QSizePolicy, QSpinBox, QToolButton,
                               QTreeWidgetItem, QVBoxLayout, QWidget)

from . import chrome, icons, sessionlog, theme, training_tools, widgets
from .label_tab import LAYER_COLORS
from .pickers import LayerPicker
from .widgets import (Choice, FoldSection, OneLine, Page, SliderRow, TrainingCurve, _list_tree, button, form_row, label,
                      row, swatch_icon)


def _fit_rows(tree, most=6):
    """A list as tall as its rows (up to `most`, then it scrolls), so short lists don't leave a gap."""
    n = tree.topLevelItemCount()
    rh = tree.sizeHintForRow(0) if n else 24
    tree.setFixedHeight(max(1, min(n, most)) * (rh or 24) + 2 * tree.frameWidth() + 2)


def _mm2_text(mm2):
    """An area for the class and slide lists: 0.042 mm², 3.1 mm², 120 mm²."""
    if mm2 <= 0:
        return "—"
    return f"{mm2:.2g} mm²" if mm2 < 1 else f"{mm2:.1f} mm²" if mm2 < 100 else f"{mm2:,.0f} mm²"


def _cf(name):
    return " ".join((name or "").split()).casefold()


def _set_primary(b, on):
    """The one button to press next is the filled one."""
    name = "primary" if on else ""
    if b.objectName() != name:
        b.setObjectName(name)
        b.style().unpolish(b)
        b.style().polish(b)


class _TypeCard(QPushButton):
    """One type of model to train: its name, what it does, and how long it takes or what it still needs."""

    def __init__(self, kind, name, about):
        super().__init__()
        self.kind, self.name = kind, name
        self.setObjectName("typeCard")
        self.setAccessibleName(name)
        self.setCursor(Qt.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.title, self.about, self.note = label(name, "cardName"), label(about, "dim"), label("", "faint")
        v = QVBoxLayout(self)
        v.setContentsMargins(12, 10, 12, 11)
        v.setSpacing(4)
        v.addWidget(self.title)
        v.addWidget(self.about)
        v.addWidget(self.note)
        for w in (self.title, self.about, self.note):
            w.setAttribute(Qt.WA_TransparentForMouseEvents)
            w.setMinimumWidth(0)

    def text(self):
        return self.name

    def sizeHint(self):
        return self.layout().sizeHint()

    def minimumSizeHint(self):
        return self.layout().minimumSize()

    def say(self, note, warn=False, enabled=True):
        self.note.setText(note)
        name = "noteWarn" if warn else "faint"
        if self.note.objectName() != name:
            self.note.setObjectName(name)
            self.note.style().unpolish(self.note)
            self.note.style().polish(self.note)
        self.setEnabled(enabled)

    def paintEvent(self, e):
        super().paintEvent(e)
        if self.isEnabled():                             # ("goes on from here"; drawn, so it follows the theme)
            icons.icon("chevron_right", 14, theme.TEXT_DIM).paint(QPainter(self), self.width() - 28, 12, 14, 14)


class _NameEdit(QLineEdit):
    """The open model's name, as a heading. Double-click it (or ⋯ > Rename) to change it."""
    wanted = Signal()

    def __init__(self):
        super().__init__()
        self.setObjectName("modelName")
        self.setMinimumWidth(40)
        self.edit(False)

    def edit(self, on):
        self.setReadOnly(not on)
        self.setFocusPolicy(Qt.StrongFocus if on else Qt.NoFocus)
        self.setContextMenuPolicy(Qt.DefaultContextMenu if on else Qt.NoContextMenu)
        self.setCursor(Qt.IBeamCursor if on else Qt.ArrowCursor)
        self.setProperty("editing", bool(on))
        self.style().unpolish(self)
        self.style().polish(self)

    def show_name(self, name):
        self.setText(name)
        self.setCursorPosition(0)
        self.deselect()
        self.setToolTip(name)

    def mousePressEvent(self, e):
        if not self.isReadOnly():
            super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if not self.isReadOnly():
            super().mouseMoveEvent(e)

    def mouseDoubleClickEvent(self, e):
        if self.isReadOnly():
            self.wanted.emit()
        else:
            super().mouseDoubleClickEvent(e)


class _Radio(QRadioButton):
    """A layer to run in; a name too long for the panel ends in "…" (the tooltip has it all)."""

    def __init__(self, name):
        super().__init__()
        self.name = name
        self.setAccessibleName(name)
        self._fit()

    def text(self):
        return self.name

    def minimumSizeHint(self):
        return QSize(60, super().minimumSizeHint().height())

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._fit()

    def _fit(self):
        shown = self.fontMetrics().elidedText(self.name, Qt.ElideRight, max(40, self.width() - 30))
        QRadioButton.setText(self, shown.replace("&", "&&"))
        self.setToolTip(self.name if shown != self.name else "")


class _Where(QWidget):
    """Where to run: the whole slide, the part in view, or one annotation layer, picked from the list under it. The
    choices are "slide", "view" and "layer:<name>", with a combo box's names."""
    currentIndexChanged = Signal(int)

    def __init__(self):
        super().__init__()
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(8)
        self.choice = Choice([("Slide", "slide", "The entire slide"), ("View", "view", "The part of the slide you see"),
                              ("Layer", "layer", "Inside one annotation layer")])
        self.choice.currentIndexChanged.connect(self._changed)
        v.addWidget(self.choice)
        self.list = QScrollArea()
        self.list.setWidgetResizable(True)
        self.list.setFrameShape(QScrollArea.NoFrame)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        v.addWidget(self.list)
        self.group = QButtonGroup(self)
        self.names, self.layer = [], None
        self.set_layers([])

    def set_layers(self, names):
        """The slide's annotation layers with shapes. True if they changed."""
        names = list(names)
        if names == self.names and self.list.widget() is not None:
            return False
        self.names = names
        if self.layer not in names:
            self.layer = names[0] if names else None
        for b in self.group.buttons():
            self.group.removeButton(b)
        box = QWidget()
        v = QVBoxLayout(box)
        v.setContentsMargins(2, 0, 0, 0)
        v.setSpacing(6)
        for n in names:
            b = _Radio(n)
            b.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
            b.setChecked(n == self.layer)
            b.clicked.connect(lambda _c=False, n=n: self._layer(n))
            self.group.addButton(b)
            v.addWidget(b)
        v.addStretch()
        self.list.setWidget(box)
        rows = min(len(names), 6)
        self.list.setFixedHeight(max(1, rows * (QRadioButton().sizeHint().height() + 6)))
        b = self.choice.buttons()[2]
        b.setEnabled(bool(names))
        b._tip = "Inside one annotation layer" if names else "This slide has no annotations yet"
        b._fit()
        if not names and self.choice.currentData() == "layer":
            self.choice.setCurrentIndex(0)
        self._show()
        return True

    def _show(self):
        self.list.setVisible(self.choice.currentData() == "layer" and bool(self.names))

    def _layer(self, name):
        if name != self.layer:
            self.layer = name
            self._changed()

    def _changed(self, *_):
        self._show()
        self.currentIndexChanged.emit(self.currentIndex())

    def _all(self):
        return ["slide", "view"] + [f"layer:{n}" for n in self.names]

    def count(self):
        return len(self._all())

    def itemData(self, i):
        return self._all()[i]

    def findData(self, data):
        return self._all().index(data) if data in self._all() else -1

    def currentData(self):
        d = self.choice.currentData()
        return f"layer:{self.layer}" if d == "layer" else d

    def currentIndex(self):
        return self.findData(self.currentData())

    def setCurrentIndex(self, i):
        if not 0 <= i < self.count():
            return
        d = self._all()[i]
        if d.startswith("layer:"):
            self.layer = d[6:]
            for b, n in zip(self.group.buttons(), self.names):
                b.setChecked(n == self.layer)
            if self.choice.currentIndex() == 2:
                self._changed()
        self.choice.setCurrentIndex(min(i, 2))


class TrainTab(Page):
    """Train: the place to make, train and run AI models, one at a time. It starts with one question, train a new model
    or open a saved one; a new one is then one of the types (`choose_box`). After that the tab is that model's own page:
    its name, Back and ⋯ (rename, duplicate, delete), what this computer still needs to train it, and its steps in the
    order they are done, each folding into one line:

    1 Classes   the names the model learns. A class learns from every annotation layer with its name (capitals and
                spaces ignored), or, when chosen by hand (⋯ > Choose layers…), from those layers only.
    2 Slides    filled in by itself: every library slide with layers of the classes, ticked; untick one to leave it out.
    3 Train     the settings, the Train button (with what it still needs), the result.
    4 Run       there once training starts: the Live Preview, and running it on the open slide.

    Opening a model folds the steps that are done. Nothing here is a dropdown: choices are buttons side by side.

    Models save themselves as they change. The main window fills in `host` (an object with: slide_key(slide),
    library_slides(), layer_catalog(), label_summary(slides, [layer ids per class]),
    delete_model(model), active_slide(), and the actions train(model), run(model),
    cancel())."""
    message = Signal(str)
    changed = Signal(object)            # a model changed (the main window saves it)
    resolutionPreview = Signal(float)   # µm/px being looked at in the Resolution list (the viewer shows its size)
    previewToggled = Signal(bool)       # the Live Preview button (the same switch as View > Live Preview)

    RES_TEXT = {1.0: "1", 2.0: "2", 4.0: "4", 8.0: "8"}
    ABOUT = {"quick": ("Tissue types, in small squares", "Trains in seconds"),        # the choose-one page
             "deep": ("Tissue types, with exact borders", "Trains in minutes"),
             "phenotype": ("Sorts nuclei into cell types", "Trains in minutes"),
             "cells": ("Finds nuclei", "Learns from corrected dots")}

    def __init__(self):
        super().__init__()
        from .tissue_model import TYPES
        self.TYPES = TYPES
        self.host = None
        self.models_window = None                  # pickers.ModelsWindow, once opened
        self.models = []
        self.index = -1                            # no model open: the tab starts fresh
        self._busy = False
        self._startup_cancelling = False
        self._stopping = False
        self._status_model = None
        self._model_status = {}
        self._rebuilding = False
        self._summary = []                         # [(slide, key, [mm² per class])]: every slide with class layers
        self._sources = []                         # cell detection: nucleus_training.Source per listed slide
        self._links = []                           # [layer ids] per class, as resolved for the current model
        self._choosing = False                     # no model open: which type to train, rather than open or train
        self._folded_for = None                    # the model whose steps were folded as it opened

        # ---- which model: train a new one or open one; which type; then the open model's name and state
        self.top = s = self.add(QWidget())
        s.title_text = "Model"                     # (the session log says where a click was)
        tv = QVBoxLayout(s)
        tv.setContentsMargins(14, 14, 14, 16)
        tv.setSpacing(0)
        self.empty_box = QWidget()
        ev = QVBoxLayout(self.empty_box)
        ev.setContentsMargins(0, 0, 0, 0)
        ev.setSpacing(10)
        ev.addWidget(label("MODEL", "sectionTitle"))
        ev.addSpacing(2)
        self.new_btn = button("Train a new model", primary=True, icon="plus")
        self.new_btn.clicked.connect(lambda: self.choose_type())
        self.open_btn = button("Open a model…", icon="folder")
        self.open_btn.setToolTip("Open a model\nBrowse and manage your models")
        self.open_btn.clicked.connect(lambda: self.show_models())
        for bt in (self.new_btn, self.open_btn):
            bt.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            bt.setMinimumWidth(0)
            ev.addWidget(bt)
        tv.addWidget(self.empty_box)

        def back():
            b = button("Back", icon="chevron_left", obj="back")
            b.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
            return b
        self.choose_box = QWidget()
        cv = QVBoxLayout(self.choose_box)
        cv.setContentsMargins(0, 0, 0, 0)
        cv.setSpacing(8)
        self.choose_back = back()
        self.choose_back.clicked.connect(lambda: self.choose_type(False))
        cv.addWidget(self.choose_back, 0, Qt.AlignLeft)
        cv.addWidget(label("What do you want to train?", "pageTitle"))
        cv.addWidget(label("Choose one", "dim"))
        cv.addSpacing(2)
        self.cards = {}
        for kind, name, _tip, ready in self.TYPES:
            c = self.cards[kind] = _TypeCard(kind, name, self.ABOUT[kind][0])
            c.setVisible(ready)
            c.clicked.connect(lambda _c=False, k=kind: self.new_model(k))
            cv.addWidget(c)
        tv.addWidget(self.choose_box)

        self.model_box = QWidget()
        mv = QVBoxLayout(self.model_box)
        mv.setContentsMargins(0, 0, 0, 0)
        mv.setSpacing(6)
        self.back_btn = back()
        self.back_btn.clicked.connect(lambda: self.close_model())
        mv.addWidget(self.back_btn, 0, Qt.AlignLeft)
        mr = QHBoxLayout()
        mr.setContentsMargins(-3, 0, 0, 0)               # (a text field starts its text 3 px in)
        mr.setSpacing(4)
        self.name_edit = _NameEdit()
        self.name_edit.wanted.connect(self.rename_model)
        self.name_edit.editingFinished.connect(lambda: QTimer.singleShot(0, self._finish_rename))
        mr.addWidget(self.name_edit, 1)
        self.more_btn = QToolButton()
        self.more_btn.setObjectName("iconButton")
        self.more_btn.setIcon(icons.icon("more", 16))
        self.more_btn.setToolTip("Model options\nRename, duplicate or delete")
        self.more_btn.clicked.connect(
            lambda: self._model_menu(self.more_btn.mapToGlobal(QPoint(0, self.more_btn.height()))))
        mr.addWidget(self.more_btn)
        mv.addLayout(mr)
        self.type_label = label("", "dim")
        self.type_label.setWordWrap(True)
        self.status = label("", "badge")
        mv.addLayout(row(self.type_label, None, self.status))
        self.tools_box = training_tools.ToolsBox()       # (what this computer still needs to train it)
        self.tools_box.changed.connect(self._refresh_state)
        self.tools_box.message.connect(self.message)
        tv.addWidget(self.model_box)
        tv.addSpacing(10)
        tv.addWidget(self.tools_box)                     # (while it downloads, also on the first pages)
        self.sections = []

        # ---- classes
        self.add_class_btn = QToolButton()
        self.add_class_btn.setObjectName("iconButton")
        self.add_class_btn.setIcon(icons.icon("plus", 16))
        self.add_class_btn.setToolTip("Add class")
        self.add_class_btn.clicked.connect(
            lambda: self._add_class_menu(self.add_class_btn.mapToGlobal(QPoint(0, self.add_class_btn.height()))))

        self.classes_step = s = self.add(FoldSection("1  Classes", trailing=self.add_class_btn))
        self.sections.append(s)
        self.class_hint = label("", "faint", wrap=True)
        s.add(self.class_hint)
        self.class_list = widgets.data_table(_list_tree(3))
        self.class_list.setRootIsDecorated(False)
        self.class_list.setIndentation(0)
        self.class_list.header().setSectionResizeMode(2, QHeaderView.Fixed)
        self.class_list.header().resizeSection(2, 26)
        self.class_list.customContextMenuRequested.connect(self._class_menu)
        self.class_list.itemChanged.connect(self._class_renamed)
        s.add(self.class_list)

        # ---- slides (found by themselves; untick to leave one out)
        self.slide_badge = label("0", "badge")
        self.slide_badge.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.add_slide_btn = QToolButton()               # (cell detection: its slides are added with their layer)
        self.add_slide_btn.setObjectName("iconButton")
        self.add_slide_btn.setIcon(icons.icon("plus", 16))
        self.add_slide_btn.setToolTip("Add slide\nWith the layer that marks its checked area")
        self.add_slide_btn.clicked.connect(
            lambda: self._add_slide_menu(self.add_slide_btn.mapToGlobal(QPoint(0, self.add_slide_btn.height()))))
        slide_side = QWidget()
        slide_side.setLayout(row(self.slide_badge, self.add_slide_btn))
        slide_side.layout().setContentsMargins(0, 0, 8, 0)
        self.slides_step = s = self.add(FoldSection("2  Slides", trailing=slide_side))
        self.sections.append(s)
        self.slide_hint = label("", "faint", wrap=True)
        s.add(self.slide_hint)
        self.slide_list = widgets.data_table(_list_tree(3))
        self.slide_list.header().setSectionResizeMode(2, QHeaderView.Fixed)
        self.slide_list.header().resizeSection(2, 26)
        self.slide_list.setRootIsDecorated(False)
        self.slide_list.setIndentation(0)
        self.slide_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.slide_list.itemChanged.connect(self._slide_ticked)
        self.slide_list.customContextMenuRequested.connect(self._slide_menu)
        s.add(self.slide_list)

        # ---- training
        self.train_step = s = self.add(FoldSection("3  Train"))
        self.sections.append(s)
        self.val_mode = Choice([("Off", "off", "No validation"), ("Areas", "areas", "Keeps back part of every slide"),
                                ("Slides", "slides", "Keeps back entire slides")])
        self.val_mode.setAccessibleName("Validation")
        self.val_mode.activated.connect(self._val_mode_changed)
        s.add(label("Validation", "kvKey"))
        s.add(self.val_mode)
        self.val_row = SliderRow("Kept for validation", 10, 50, 20, 5, suffix=" %")
        self.val_row.setToolTip("Kept for validation\nThis share of your labels only checks the model")
        self.val_row.valueChanged.connect(self._val_changed)
        self.val_row.slider.sliderReleased.connect(self._update_validation_hint)
        s.add(self.val_row)
        self.res_combo = Choice()
        for mpp in (1.0, 2.0, 4.0, 8.0):
            self.res_combo.addItem(self.RES_TEXT[mpp], mpp)
        self.res_combo.setAccessibleName("Resolution")
        self.res_combo.setToolTip("Resolution\nTissue types: 1 or 2. Glass and tissue: 2 or 4")
        self.res_combo.activated.connect(self._res_changed)
        # the viewer shows how big that is, while the pointer is on a choice and on picking one
        self.res_combo.highlighted.connect(lambda i: self.resolutionPreview.emit(float(self.res_combo.itemData(i))))
        self.res_combo.activated.connect(lambda i: self.resolutionPreview.emit(float(self.res_combo.itemData(i))))
        self.res_settings = QWidget()
        rv = QVBoxLayout(self.res_settings)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.setSpacing(10)
        rv.addWidget(label("Resolution (µm per pixel, 1 is finest)", "kvKey"))
        rv.addWidget(self.res_combo)
        s.add(self.res_settings)
        self.train_btn = button("Start training", primary=True, icon="play")
        self.train_btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.train_btn.setMinimumWidth(0)
        self.train_btn.clicked.connect(self._train_clicked)
        self.continue_btn = button("Continue training", icon="play")
        self.continue_btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.continue_btn.setMinimumWidth(0)
        self.continue_btn.clicked.connect(self._continue_clicked)
        s.add(self.train_btn)                            # (one under the other: side by side they don't fit)
        s.add(self.continue_btn)
        self.ready_hint = label("", "dim", wrap=True)
        s.add(self.ready_hint)
        self.validation_hint = label("", "dim", wrap=True)
        s.add(self.validation_hint)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(6)
        self.progress.hide()
        s.add(self.progress)
        self.run_status = OneLine("dim")
        self.run_status.hide()
        s.add(self.run_status)
        self.metrics = OneLine("dim")
        s.add(self.metrics)
        self.curve = TrainingCurve()                  # always shown (empty until it trains): watch it, then Stop
        s.add(self.curve)
        self.computer = OneLine("faint")
        self.computer.setToolTip("AI runs on the card with the most memory")
        s.add(self.computer)

        # ---- running it: its look on the slide first, then where, how and the button
        self.run_step = s = self.add(FoldSection("4  Run"))
        self.sections.append(s)
        self.preview_btn = button("Live Preview", icon="tune")          # (the same switch as the left toolbar's)
        self.preview_btn.setCheckable(True)
        self.preview_btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.preview_btn.setMinimumWidth(0)
        self.preview_btn.toggled.connect(self.previewToggled)
        s.add(self.preview_btn)
        self.preview_hint = OneLine("faint")
        self.preview_hint.hide()
        s.add(self.preview_hint)
        self.unsure_box = QCheckBox("Shade unsure areas")
        self.unsure_box.setToolTip("Shade unsure\nWhite in the Live Preview where it can't decide. Label there")
        self.unsure_box.toggled.connect(lambda _on: self.host and self.host.preview_refresh())
        s.add(self.unsure_box)
        self.run_box = QWidget()                         # (once there is something to run)
        run = QVBoxLayout(self.run_box)
        run.setContentsMargins(0, 0, 0, 0)
        run.setSpacing(10)
        s.add(self.run_box)
        # pieces this small or smaller are removed from what it finds (a step after the model; no retraining)
        self.min_area = QSpinBox()
        self.min_area.lineEdit().setTextMargins(7, 0, 0, 0)  # the style sheet's padding misses spin boxes
        self.min_area.setRange(0, 1_000_000)
        self.min_area.setSingleStep(50)
        self.min_area.setSuffix(" µm²")
        self.min_area.setSpecialValueText("Off")
        self.min_area.setKeyboardTracking(False)          # typed: applies on Enter or leaving the box
        self.min_area.setMinimumWidth(72)                 # (sized for its largest value it pushed the tab past the panel)
        self.min_area.setToolTip("Smaller pieces take the surrounding class\nApplies to new runs")
        self.min_area.valueChanged.connect(self._min_area_changed)
        self.area_settings = QWidget()
        self.area_settings.setLayout(form_row("Min. size", self.min_area))
        self.min_area_note = OneLine("faint")
        run.addWidget(label("Where", "kvKey"))
        self.run_scope = _Where()
        self.run_scope.setAccessibleName("Where to run")
        run.addWidget(self.run_scope)
        self.view_anno = QCheckBox("Add an annotation of this view")
        self.view_anno.setToolTip("Annotate the view\nDraws its rectangle on the active layer when you run")
        self.view_anno.hide()
        run.addWidget(self.view_anno)
        self.cutoff_box = QWidget()
        cv = QVBoxLayout(self.cutoff_box)
        cv.setContentsMargins(0, 0, 0, 0)
        cv.setSpacing(8)
        self.cutoff_class = Choice()
        self.cutoff_class.setAccessibleName("Positive class")
        self.cutoff_class.activated.connect(self._cutoff_changed)
        cv.addWidget(label("Positive class", "kvKey"))
        cv.addWidget(self.cutoff_class)
        self.cutoff_row = SliderRow("Called from", 5, 95, 50, 5, suffix=" %")
        self.cutoff_row.setToolTip("Cut-off\nThat class from this probability up. New runs and the Live Preview")
        self.cutoff_row.valueChanged.connect(self._cutoff_changed)
        cv.addWidget(self.cutoff_row)
        run.addWidget(self.cutoff_box)
        from . import nuclei as _nuclei
        self.det_dist = SliderRow("Min. distance", 0, _nuclei.MIN_DIST_MAX, 0, 0.5, suffix=" µm", decimals=1, zero="Off")
        self.det_dist.setToolTip("Min. distance\nOf two nuclei closer than this, the likelier stays. "
                                 "New runs and the Live Preview")
        self.det_dist.valueChanged.connect(self._dist_changed)
        self.detail = Choice()
        for text, um in _nuclei.DETAILS:
            self.detail.addItem(text, um)
        self.detail.setToolTip(_nuclei.DETAIL_TIP)
        self.detail.setAccessibleName("Nucleus detail")
        self.detail.activated.connect(self._detail_changed)
        self.detail_box = QWidget()
        dv = QVBoxLayout(self.detail_box)
        dv.setContentsMargins(0, 0, 0, 0)
        dv.setSpacing(8)
        dv.addWidget(label("Nucleus detail", "kvKey"))
        dv.addWidget(self.detail)
        run.addWidget(self.detail_box)
        run.addWidget(self.det_dist)
        run.addWidget(self.area_settings)
        run.addWidget(self.min_area_note)
        self.run_target = label("", "dim", wrap=True)
        run.addWidget(self.run_target)
        self.run_btn = button("Run on this slide", icon="play")
        self.run_btn.clicked.connect(self._run_clicked)
        self.run_btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.run_btn.setMinimumWidth(0)
        run.addWidget(self.run_btn)
        self.run_progress = QProgressBar()               # running the model on the slide: its progress here
        self.run_progress.setRange(0, 1000)
        self.run_progress.setTextVisible(False)
        self.run_progress.setFixedHeight(6)
        self.run_progress.hide()
        s.add(self.run_progress)
        self._run_busy = False
        self._builtin = None
        self.run_scope.currentIndexChanged.connect(self._refresh_state)
        self.use_status = OneLine("dim")
        self.use_status.hide()
        s.add(self.use_status)
        self.finish()
        sc = QShortcut(QKeySequence(QKeySequence.Delete), self.slide_list)
        sc.setContext(Qt.WidgetShortcut)
        sc.activated.connect(self._leave_out_selected)
        self._rebuild()

    # ---------------------------------------------------------- the model
    @property
    def model(self):
        return self.models[self.index] if self.models and 0 <= self.index < len(self.models) else None

    def is_phenotype(self):
        return self.model is not None and self.model.get("kind") == "phenotype"

    def classifies_nuclei(self):
        """A phenotyper: it works on nuclei."""
        return self.is_phenotype()

    def trains_detector(self):
        """Cell detection: runs as it comes, and learns from the dots in a checked area of each slide."""
        return self.model is not None and self.model.get("kind") == "cells"

    def is_ready_made(self):
        """Runs without training: cell detection."""
        return self.trains_detector()

    def set_models(self, models):
        """The saved models (from the database), shown with the first one picked. Models saved before classes
        matched layers by name and slides were found by themselves are brought up to date once: a class whose
        layers all have its name matches by name; slides a model wasn't using are left out (unticked)."""
        self.models = list(models)
        self.index = -1                            # fresh: nothing open until you open or make a model
        if self.host:
            cat = self.host.layer_catalog()
            for m in self.models:
                if self._upgrade(m, cat):
                    self._save(m)
        self._rebuild()

    def _upgrade(self, m, cat):
        changed = False
        names = {}
        for _s, layers in cat:
            for lid, name, _col, _n in layers:
                names[lid] = _cf(name)
        for c in m.get("classes", []):
            if "auto" not in c:
                ids = c.get("layers")
                c["auto"] = not ids or all(names.get(i) == _cf(c["name"]) for i in ids)
                changed = True
        if "excluded" not in m:
            had = set(m.get("slides") or [])
            m["excluded"] = []
            if had:
                links = self._resolve(m, cat)
                found = self._candidates(cat, links)
                m["excluded"] = [self.host.slide_key(s) for s in found if self.host.slide_key(s) not in had]
            changed = True
        return changed

    def set_model(self, i):
        if self._busy:
            return
        self.index, self._choosing, self._folded_for = i, False, None
        self._rebuild()
        self.verticalScrollBar().setValue(0)

    def _save(self, m=None):
        self.changed.emit(m or self.model)

    def _type_name(self, kind):
        return next((t[1] for t in self.TYPES if t[0] == kind), kind)

    def choose_type(self, on=True):
        """The page to choose the type of a new model on, or back from it."""
        if not self._busy and self.model is None:
            self._choosing = bool(on)
            self._rebuild()

    def show_models(self):
        """The Models window: every saved model by type, to open and manage."""
        if self._busy:
            return
        from .pickers import ModelsWindow
        if self.models_window is None:
            self.models_window = ModelsWindow(self, self.window())
        w = self.models_window
        if not w.isVisible():
            w.search.clear()
            w.refresh()
            w.show()
        w.raise_()
        w.activateWindow()
        w.list.setFocus()

    def _open_picked(self, m):
        i = next((k for k, x in enumerate(self.models) if x is m), None)
        if i is not None:
            self.set_model(i)

    def close_model(self):
        """Back to a fresh tab (the model stays saved)."""
        if not self._busy:
            self.index, self._choosing = -1, False
            self._rebuild()
            self.verticalScrollBar().setValue(0)

    def _unique(self, base):
        names = {m["name"] for m in self.models}
        name, n = base, 2
        while name in names:
            name, n = f"{base} {n}", n + 1
        return name

    def _add(self, m):
        self.models.append(m)
        self.index, self._choosing, self._folded_for = len(self.models) - 1, False, None
        self._save(m)
        self._rebuild()

    def new_model(self, kind="quick"):
        from .tissue_model import new_model
        m = new_model(self._unique(self._type_name(kind)))
        m["kind"] = kind
        if kind == "phenotype":
            from . import phenotype
            m.update(mpp=phenotype.MPP, encoder=phenotype.ENCODER, nucleus_input="auto")
        if kind == "cells":
            from . import nuclei
            m["detector"] = nuclei.DEFAULT
            m["mpp"] = nuclei.USER_MPP
        self._add(m)
        self.rename_model()

    def duplicate_model(self, kind=None, m=None):
        import copy
        m = copy.deepcopy(m or self.model)
        m["id"] = None
        m["name"] = self._unique(m["name"] + " copy")
        if kind and kind != m.get("kind"):
            if m.get("kind") == "phenotype":
                from .tissue_model import DEFAULT_MPP, ENCODER_NAME
                m.update(mpp=DEFAULT_MPP, encoder=ENCODER_NAME)
            m["kind"] = kind
            m["head"], m["trained"], m["stale"] = None, False, False
            m["metrics"], m["curve"] = {}, {"train": [], "val": []}
        self._add(m)

    def rename_model(self):
        if not self.model:
            return
        e = self.name_edit
        e.edit(True)
        e.setText(self.model["name"])
        e.selectAll()
        e.setFocus()

    # ---- undo: the model list and a model's classes, in the window's history (Ctrl+Z)
    def _record(self, label, undo, redo):
        record = getattr(self.host, "record", None)
        if record is None:
            return

        def then(fn):
            def run():
                if self._busy:
                    raise RuntimeError("a model is training or running")
                fn()
                self._rebuild()
            return run
        record(label, then(undo), then(redo))

    def _set_value(self, label, m, obj, key, value, changed):
        """obj[key] = value (a model's or a class's name or color), undoable. `changed`: what to do after."""
        old = obj[key]

        def put(v):
            obj[key] = v
            changed(m)
        put(value)
        self._record(label, lambda: put(old), lambda: put(value))

    def _stale(self, m):
        if m.get("trained"):
            m["stale"] = True
        self._save(m)

    TRAINED = ("head", "trained", "stale", "metrics", "curve")

    def _put_class(self, m, c, at, kept):
        """A removed class back in its place, and the training it took with it if nothing has been trained since."""
        m["classes"].insert(min(at, len(m["classes"])), c)
        if m.get("head") is None:
            m.update(kept)
        self._save(m)

    def _finish_rename(self):
        e = self.name_edit
        if e.isReadOnly():
            return
        name = e.text().strip()
        e.edit(False)
        if name and self.model and name != self.model["name"]:
            self._set_value("rename model", self.model, self.model, "name", name, self._save)
        self._rebuild()

    def rename_to(self, m, name):
        self._set_value("rename model", m, m, "name", name, self._save)
        self._rebuild()

    def delete_model(self):
        if self.model is not None:
            self.delete_models([self.model])

    def delete_models(self, ms, parent=None):
        """Delete these saved models, asked once and undone in one step."""
        ms = [m for m in self.models if any(m is x for x in ms)]
        if not ms or self._busy:
            return
        many = len(ms) > 1
        if not chrome.ask(parent or self, "Delete models" if many else "Delete model",
                          (f"Delete these {len(ms)} models?" if many else f"Delete the model '{ms[0]['name']}'?")
                          + "\n\nResults already shown on slides stay.", "Delete"):
            return
        at = [(m, i) for i, m in enumerate(self.models) if any(m is x for x in ms)]
        opened = self.model

        def remove():
            for m in ms:
                self._remove_model(m)

        def restore():
            for m, i in at:
                self._restore_model(m, i)
            self.index = next((i for i, x in enumerate(self.models) if x is opened), self.index)
        remove()
        what = f"{len(ms)} models" if many else f"model '{ms[0]['name']}'"
        self._record(f"delete {len(ms)} models" if many else f"delete model {ms[0]['name']}", restore, remove)
        self._rebuild()
        self.message.emit(f"Deleted {what} (Ctrl+Z to undo)")

    def _remove_model(self, m):
        open_one = self.model
        at = next((i for i, x in enumerate(self.models) if x is m), None)
        if at is None:
            return
        self.models.pop(at)
        self.index = next((i for i, x in enumerate(self.models) if x is open_one), -1)
        if self.host:
            self.host.delete_model(m)

    def _restore_model(self, m, at):
        if any(x is m for x in self.models):
            return
        self.models.insert(min(at, len(self.models)), m)
        if self.host:
            self.host.restore_model(m)
        self.index = next(i for i, x in enumerate(self.models) if x is m)

    def model_menu_entries(self):
        has, free = self.model is not None, not self._busy
        entries = [("All models…", self.show_models, free),
                   ("Close model", self.close_model, has and free),
                   None,
                   ("Rename", self.rename_model, has and free),
                   ("Duplicate", lambda: self.duplicate_model(), has and free)]
        if has:
            for kind, name, _tip, ready in self.TYPES:
                if (ready and kind != self.model.get("kind") and kind in ("quick", "deep")
                        and self.model.get("kind") in ("quick", "deep")):
                    entries.append((f"Duplicate as {name.lower()}", lambda *_a, k=kind: self.duplicate_model(k), free))
        entries += [None,
                    ("Delete model", self.delete_model, has and free)]
        return entries

    def _model_menu(self, global_pos):
        widgets._menu(self, self.model_menu_entries(), self.message.emit).exec(global_pos)

    # ---------------------------------------------------------- settings
    def show_computer(self):
        """This computer's memory (free right now) and the graphics card AI runs on, under Settings."""
        if self.is_phenotype():
            device = (self.model.get("metrics") or {}).get("device")
            backend = "Apple Metal (MPS)" if sys.platform == "darwin" else "an NVIDIA GPU (CUDA)"
            self.computer.setText(f"Last trained on {device}" if device else f"Trains on {backend}",
                                  f"Phenotyping\nTrains at 0.5 µm/px on {backend}")
            return
        try:
            from . import resources
            total, free = resources.memory()
            a = resources.ai_gpu()
            gpu = "no AI graphics card" if not a else a[1]
            if sys.platform == "darwin":
                gpu = "Apple Metal" if training_tools.ready() else "CPU inference"
            for w in ("NVIDIA ", "GeForce ", "Intel(R) ", "AMD ", "Radeon(TM) "):
                gpu = gpu.replace(w, "")
            self.computer.setText(f"{round(total / resources.GB)} GB ({resources.size_text(free)} free), {gpu}",
                                  "This computer: " + resources.summary())
        except Exception:
            self.computer.setText("")

    def _res_changed(self, _i):
        m = self.model
        if m is not None:
            m["mpp"] = float(self.res_combo.currentData())
            self._mark_stale()
            self._show_min_area_note()

    def _val_mode_changed(self, _i):
        m = self.model
        if m is not None:
            m["val_mode"] = self.val_mode.currentData()
            self._mark_stale()
            self._update_validation_hint()

    def _min_area_changed(self, v):
        m = self.model
        self._show_min_area_note()
        if m is None or self._rebuilding or float(m.get("min_area") or 0) == float(v):
            return
        m["min_area"] = float(v)
        self._save()
        if self.host is not None and hasattr(self.host, "min_area_changed"):
            self.host.min_area_changed(m)

    def _show_min_area_note(self):
        """What the size means at this model's resolution: its map's finest square."""
        m = self.model
        if m is None:
            return
        mpp = float(m.get("mpp", 2.0))
        side = mpp if m.get("kind") == "deep" else mpp * 4          # µm per map cell (area classifier: 4 x 4 px)
        a = float(self.min_area.value())                            # (what the box says, saved or not yet)
        n = int(a // (side * side)) if a else 0
        tip = (f"The model's map is made of {side:g} × {side:g} µm squares ({side * side:g} µm² each); "
               f"{a:,.0f} µm² is about {np.sqrt(a):.0f} × {np.sqrt(a):.0f} µm." if a else "")
        self.min_area_note.setText(f"Up to {n:,} map squares of {side:g} × {side:g} µm" if a and n else
                                   f"Under one {side:g} × {side:g} µm square: nothing removed" if a else
                                   f"Map squares: {side:g} × {side:g} µm", tip)

    def _val_changed(self, v):
        m = self.model
        if m is not None and not self._rebuilding:
            m["val_share"] = int(v)
            self._save()
            if not self.val_row.slider.isSliderDown():
                self._update_validation_hint()

    def _mark_stale(self):
        """Something the training depends on changed: the model needs training again (its trained part is kept
        until then, so it can still be run)."""
        m = self.model
        if m.get("trained"):
            m["stale"] = True
        self._save()
        self._refresh_state()

    # ---------------------------------------------------------- classes
    def _resolve(self, m, cat):
        """[layer ids] per class: by name, or the ones chosen by hand."""
        by_name = {}
        for _s, layers in cat:
            for lid, name, _col, _n in layers:
                by_name.setdefault(_cf(name), []).append(int(lid))
        return [list(by_name.get(_cf(c["name"]), [])) if c.get("auto", True) else [int(i) for i in c.get("layers")
                or []] for c in m["classes"]]

    def _add_class_menu(self, global_pos):
        m = self.model
        if m is None:
            return
        menu = QMenu(self)
        have = {_cf(c["name"]) for c in m["classes"]}
        found = {}
        phen = self.is_phenotype()
        catalog = (self.host.cell_catalog() if phen else self.host.layer_catalog()) if self.host else []
        for s, labels in catalog:
            for _id, name, col, n in labels:
                if n and _cf(name) not in have:
                    f = found.setdefault(_cf(name), [name, col, set()])
                    f[2].add(id(s))
        fresh = sorted(found.values(), key=lambda f: (-len(f[2]), f[0].casefold()))
        if fresh:
            head = menu.addAction("Your painted cell classes" if phen else "Your annotation layers")
            head.setEnabled(False)
            if phen and len(fresh) > 1:
                menu.addAction("Import all painted classes", lambda: self._import_painted_classes(fresh))
            for name, col, slides in fresh[:24]:
                k = len(slides)
                a = menu.addAction(swatch_icon(col or LAYER_COLORS[0], 12),
                                   f"{name}\t{k} slide{'s' if k != 1 else ''}")
                a.triggered.connect(lambda _c=False, n=name, col=col: self.add_class(n, col))
            menu.addSeparator()
        menu.addAction("New class…", lambda: self.add_class(None, None))
        menu.exec(global_pos)

    def _import_painted_classes(self, classes):
        self.model["classes"].extend({"name": name, "color": color, "auto": True, "layers": []}
                                     for name, color, _slides in classes)
        self._classes_changed()

    def add_class(self, name=None, color=None):
        m = self.model
        if m is None:
            return
        cs = m["classes"]
        used = {c["color"] for c in cs}
        color = color if color and color not in used else next((c for c in LAYER_COLORS if c not in used),
                                                              LAYER_COLORS[len(cs) % len(LAYER_COLORS)])
        edit = name is None
        if edit:
            names = {c["name"].casefold() for c in cs}
            name, n = "New class", 2
            while name.casefold() in names:
                name, n = f"New class {n}", n + 1
        c = {"name": name, "color": color, "auto": True, "layers": []}
        kept = {k: m.get(k) for k in self.TRAINED}
        cs.append(c)
        self._classes_changed()

        def take():
            m["classes"][:] = [x for x in m["classes"] if x is not c]
            if m.get("head") is None:
                m.update(kept)
            self._save(m)

        def again():
            m["classes"].append(c)
            m.update(head=None, trained=False, stale=False, metrics={}, curve={"train": [], "val": []})
            self._save(m)
        self._record("add class", take, again)
        if edit:
            it = self.class_list.topLevelItem(len(cs) - 1)
            self.class_list.setCurrentItem(it)
            self.class_list.editItem(it, 0)

    def _classes_changed(self):
        m = self.model
        m["head"], m["trained"], m["stale"] = None, False, False        # different classes: train again
        m["metrics"], m["curve"] = {}, {"train": [], "val": []}
        self._save()
        self._rebuild()

    def _class_renamed(self, item, column):
        if column != 0 or self.model is None:
            return
        name = " ".join(item.text(0).split())
        ci = item.data(0, Qt.UserRole)
        others = {c["name"].casefold() for k, c in enumerate(self.model["classes"]) if k != ci}
        if name and name.casefold() not in others and name != self.model["classes"][ci]["name"]:
            m = self.model
            self._set_value("rename class", m, m["classes"][ci], "name", name, self._stale)
            self._refresh_state()
        QTimer.singleShot(0, self._rebuild)

    def delete_class(self, ci):
        m = self.model
        kept = {k: m.get(k) for k in self.TRAINED}
        c = m["classes"].pop(ci)
        self._classes_changed()

        def again():
            m["classes"][:] = [x for x in m["classes"] if x is not c]
            m.update(head=None, trained=False, stale=False, metrics={}, curve={"train": [], "val": []})
            self._save(m)
        self._record(f"remove class {c['name']}", lambda: self._put_class(m, c, ci, kept), again)
        detail = "cell labels are untouched" if self.is_phenotype() else "its annotations are untouched"
        self.message.emit(f"Removed the class '{c['name']}' ({detail}). Ctrl+Z undoes it")

    def class_menu_entries(self, ci):
        c = self.model["classes"][ci]
        it = self.class_list.topLevelItem(ci)

        def recolour():
            col = widgets._pick_colour(self, c["color"], f"Color for {c['name']}")
            if col and col != c["color"]:
                self._set_value("change class color", self.model, c, "color", col, self._save)
                self._rebuild()
        match = [] if self.is_phenotype() else [
            ("Choose layers…", lambda: self.choose_layers(ci)),
            (f"Use every layer named '{c['name']}'", lambda: self.match_by_name(ci), not c.get("auto", True)),
            None,
        ]
        return match + [("Rename\tF2", lambda: self.class_list.editItem(it, 0)),
                ("Change color…", recolour),
                None,
                ("Remove class", lambda: self.delete_class(ci))]

    def _class_menu(self, pos):
        it = self.class_list.itemAt(pos)
        if self.model is None or self._busy:
            return
        if it is None:
            entries = [("Add class", lambda: self._add_class_menu(self.class_list.viewport().mapToGlobal(pos)))]
        else:
            entries = self.class_menu_entries(it.data(0, Qt.UserRole))
        widgets._menu(self.class_list, entries, self.message.emit).exec(self.class_list.viewport().mapToGlobal(pos))

    def _class_more(self, ci, btn):
        if self.model is None or self._busy:
            return
        widgets._menu(self.class_list, self.class_menu_entries(ci), self.message.emit).exec(
            btn.mapToGlobal(QPoint(0, btn.height())))

    def match_by_name(self, ci):
        c = self.model["classes"][ci]
        c["auto"], c["layers"] = True, []
        self._mark_stale()
        self._rebuild()

    def choose_layers(self, ci):
        """Which annotation layers the class learns from, chosen by hand (it then no longer matches by name)."""
        m = self.model
        if m is None or not self.host:
            return
        cat = self.host.layer_catalog()
        shown = [dict(c, layers=ids) for c, ids in zip(m["classes"], self._resolve(m, cat))]
        dlg = LayerPicker(cat, shown, ci, self.training_slides(), self.window())
        try:
            from .dialogs import dark_title_bar
            dark_title_bar(dlg)
        except Exception:
            pass
        if dlg.exec() == QDialog.Accepted:
            self.set_class_layers(ci, dlg.chosen())

    def set_class_layers(self, ci, ids):
        c = self.model["classes"][ci]
        c["auto"], c["layers"] = False, [int(i) for i in ids]
        self._mark_stale()
        self._rebuild()

    # ---------------------------------------------------------- slides
    def _candidates(self, cat, links):
        """The library slides with shapes in layers of the classes, in library order."""
        want = {int(i) for ids in links for i in ids}
        return [s for s, layers in cat if any(lid in want and n for lid, _nm, _c, n in layers)]

    def _phenotype_summary(self, names):
        found, counts = [], []
        if self.host:
            keys = [_cf(name) for name in names]
            for slide, cell_classes in self.host.cell_catalog():
                by_name = {}
                for _, name, _, count in cell_classes:
                    key = _cf(name)
                    by_name[key] = by_name.get(key, 0) + count
                row = [by_name.get(key, 0) for key in keys]
                if any(row):
                    found.append(slide)
                    counts.append(row)
        return found, counts

    def training_slides(self):
        """The slides the model learns from: those found, less the ones left out."""
        m = self.model
        if m is None or not self.host:
            return []
        out = set(m.get("excluded") or [])
        if self.trains_detector():
            found = self._dot_slides(m)
        elif self.is_phenotype():
            found, _ = self._phenotype_summary([c["name"] for c in m["classes"]])
        else:
            cat = self.host.layer_catalog()
            found = self._candidates(cat, self._resolve(m, cat))
        return [s for s in found if self.host.slide_key(s) not in out]

    # ---- cell detection: slides added by hand, each with the layer that marks its checked area
    def _dot_slides(self, m):
        have = m.get("dot_layers") or {}
        return [s for s in self.host.library_slides() if self.host.slide_key(s) in have] if self.host else []

    def set_dot_layer(self, slide, layer):
        """Train on `slide` where its annotation layer (id) `layer` is; None takes the slide off the list. Undoable."""
        m, key = self.model, self.host.slide_key(slide)
        old, was, stale = dict(m.get("dot_layers") or {}), list(m.get("excluded") or []), m.get("stale")
        new = {k: v for k, v in old.items() if k != key}
        if layer is not None:
            new[key] = int(layer)
        if new == old and key not in was:
            return

        def put(layers, excluded, needs):
            m["dot_layers"], m["excluded"], m["stale"] = dict(layers), list(excluded), needs
            self._save(m)
        after = [k for k in was if k != key]
        put(new, after, bool(m.get("trained")))
        self._record("change training slides", lambda: put(old, was, stale),
                     lambda: put(new, after, bool(m.get("trained"))))
        self._rebuild()

    def dot_layer_entries(self, slide, layers):
        now = (self.model.get("dot_layers") or {}).get(self.host.slide_key(slide))
        return [(("✓ " if lid == now else "") + name, lambda *_a, i=lid: self.set_dot_layer(slide, i))
                for lid, name, _color, n in layers if n]

    def add_slide_entries(self):
        """The + of the Slides section: the open slide's layers, then the other slides', each to choose from."""
        cat = [(s, layers) for s, layers in self.host.layer_catalog() if any(n for *_x, n in layers)]
        here = self.host.active_slide()
        first = next((layers for s, layers in cat if s is here), None)
        entries = []
        if here is not None:
            entries.append((f"{here.name}, checked area:" if first else f"{here.name} has no annotations yet",
                            None, False))
            entries += self.dot_layer_entries(here, first or [])
        others = [(s.name, self.dot_layer_entries(s, layers)) for s, layers in cat if s is not here]
        if others:
            entries += [None] if entries else []
            entries += others
        return entries or [("Annotate a slide first (Label tab)", None, False)]

    def _add_slide_menu(self, global_pos):
        if self.model is not None and self.host and not self._busy:
            widgets._menu(self, self.add_slide_entries(), self.message.emit).exec(global_pos)

    def _slide_more(self, slide, btn):
        if self.model is None or self._busy:
            return
        self.slide_list.setCurrentItem(None)
        widgets._menu(self.slide_list, self.dot_slide_entries([slide]), self.message.emit).exec(
            btn.mapToGlobal(QPoint(0, btn.height())))

    def dot_slide_entries(self, slides):
        """The menu of training slides: another layer (one slide), leave out or use again, remove."""
        ex = set(self.model.get("excluded") or [])
        out = [s for s in slides if self.host.slide_key(s) in ex]
        entries = []
        if len(slides) == 1:
            layers = next((ls for s, ls in self.host.layer_catalog() if s is slides[0]), [])
            pick = self.dot_layer_entries(slides[0], layers)
            entries = [("Checked area", pick, bool(pick)), None]
        return entries + [("Leave out\tDel", lambda: self.set_left_out(slides), len(out) < len(slides)),
                          ("Use again", lambda: self.set_left_out(out, False), bool(out)),
                          None,
                          ("Remove from list", lambda: [self.set_dot_layer(s, None) for s in slides])]

    def _rebuild_detector(self, m):
        """Cell detection's Slides and Train sections."""
        found = self._dot_slides(m)
        keys = [self.host.slide_key(s) for s in found] if self.host else []
        self._sources = self.host.dot_sources(m, found) if found else []
        dots = [int(q.inside.sum()) for q in self._sources]
        self._summary = [(s, k, [n]) for s, k, n in zip(found, keys, dots)]
        names = {}
        for s, layers in (self.host.layer_catalog() if found else []):
            names.update({lid: name for lid, name, _c, n in layers if n})
        ex = set(m.get("excluded") or [])
        t = self.slide_list
        t.blockSignals(True)
        t.clear()
        for s, k, (n,) in self._summary:
            layer = names.get(m["dot_layers"][k])
            short = layer if layer is None or len(layer) <= 14 else layer[:13] + "…"
            it = QTreeWidgetItem(t, [f"Copy: {s.name}" if getattr(s, "copy_of", None) else s.name,
                                     "⚠ No layer" if layer is None else f"{short}: {n:,}", ""])
            it.setData(0, Qt.UserRole, s)
            it.setFlags((it.flags() | Qt.ItemIsUserCheckable) & ~Qt.ItemIsEditable)
            it.setCheckState(0, Qt.Unchecked if k in ex else Qt.Checked)
            it.setTextAlignment(1, Qt.AlignRight | Qt.AlignVCenter)
            it.setForeground(1, QColor(theme.TEXT_FAINT if k in ex else theme.TEXT_DIM if layer else theme.WARN))
            if k in ex:
                it.setForeground(0, QColor(theme.TEXT_FAINT))
            tip = (f"{s.name}\nIts layer is gone or empty: choose another with ⋯" if layer is None else
                   f"{s.name}\n{n:,} dots in layer '{layer}'") + ("\nLeft out" if k in ex else "")
            it.setToolTip(0, tip)
            it.setToolTip(1, tip)
            b = QToolButton()
            b.setObjectName("rowButton")
            b.setIcon(icons.icon("more", 14, theme.TEXT_FAINT, hover_color=theme.TEXT))
            b.setToolTip("Layer, leave out, remove")
            b.setFixedSize(24, 24)
            b.clicked.connect(lambda _c=False, s=s, b=b: self._slide_more(s, b))
            t.setItemWidget(it, 2, b)
        t.blockSignals(False)
        t.setVisible(bool(self._summary))
        _fit_rows(t, most=8)
        n_in = sum(k not in ex for k in keys)
        self.slide_badge.setText(f"{n_in} of {len(keys)}" if n_in != len(keys) else str(n_in))
        self.slide_hint.setText("" if found else "Draw around an area where every cell has a dot and nothing else does. "
                                                 "Then add its layer with +")
        self.slide_hint.setVisible(not found)

    def set_left_out(self, slides, out=True):
        """Leave slides out of the training (or take them back in)."""
        m = self.model
        if m is None or not self.host:
            return
        ex = list(m.get("excluded") or [])
        for s in slides:
            k = self.host.slide_key(s)
            if out and k not in ex:
                ex.append(k)
            elif not out and k in ex:
                ex.remove(k)
        if ex != list(m.get("excluded") or []):
            m["excluded"] = ex
            self._mark_stale()
        self._rebuild()

    def _slide_ticked(self, item, column):
        if column != 0 or self._rebuilding:
            return
        s, out = item.data(0, Qt.UserRole), item.checkState(0) != Qt.Checked
        if s is not None:
            QTimer.singleShot(0, lambda: self.set_left_out([s], out))

    def _selected_slides(self):
        return [it.data(0, Qt.UserRole) for it in self.slide_list.selectedItems()]

    def _leave_out_selected(self):
        if not self._busy:
            self.set_left_out(self._selected_slides())

    def _slide_menu(self, pos):
        it = self.slide_list.itemAt(pos)
        if self.model is None or self._busy or it is None:
            return
        if not it.isSelected():
            self.slide_list.setCurrentItem(it)
        sel = self._selected_slides()
        if self.trains_detector():
            widgets._menu(self.slide_list, self.dot_slide_entries(sel), self.message.emit).exec(
                self.slide_list.viewport().mapToGlobal(pos))
            return
        ex = set(self.model.get("excluded") or [])
        ins = [s for s in sel if self.host.slide_key(s) in ex]
        entries = [("Leave out\tDel", lambda: self.set_left_out(sel), len(ins) < len(sel)),
                   ("Use again", lambda: self.set_left_out(ins, False), bool(ins))]
        widgets._menu(self.slide_list, entries, self.message.emit).exec(self.slide_list.viewport().mapToGlobal(pos))

    # ---------------------------------------------------------- showing it
    def refresh_counts(self):
        """Re-read the classes' layers and the slides (after annotation edits)."""
        self._rebuild()

    def set_preview_state(self, on, ok, why=""):
        """The Live Preview button as the box is (on / off) and whether it can open (a model and a slide);
        while it is off, a line says what it would show."""
        b = self.preview_btn
        if b.isChecked() != on:
            b.blockSignals(True)
            b.setChecked(on)
            b.blockSignals(False)
        b.setEnabled(ok)
        cells = self.model is not None and self.model.get("kind") == "cells"
        b.setToolTip(why if not ok else "Close the Live Preview (Ctrl+L)" if on else
                     "Live Preview (Ctrl+L)\nThe model under a box")
        hint = ("" if on or self.model is None else
                why if not ok else
                "See the nuclei it finds under the box" if cells else
                "Watch it learn on the slide" if self._training_now() else
                "Try it on part of the slide first")
        if self.preview_hint.text() != hint:
            self.preview_hint.setText(hint)
        self.preview_hint.setVisible(bool(hint))

    @property
    def run_model(self):
        """What Run runs: the open model."""
        return self.model

    @property
    def builtin(self):
        """The built-in nucleus detector, with the detail and least distance Find nuclei uses."""
        if self._builtin is None:
            self._builtin = self.host.detector_model()
        return self._builtin

    def _fill_scopes(self):
        """The layers Run can be limited to: each annotation layer that has shapes. True if they changed."""
        return self.run_scope.set_layers(dict.fromkeys(self.host.run_layers()) if self.host else [])

    def layers_changed(self):
        """The open slide's annotations changed: the layers to run in may have."""
        if self._fill_scopes() or str(self.run_scope.currentData()).startswith("layer:"):
            self._refresh_run_target()

    def _run_clicked(self):
        if not (self.host and self.run_model):
            return
        if self._run_busy:
            self.host.cancel()                               # (Run is Stop while it runs)
            return
        scope = self.run_scope.currentData()
        if scope == "view":
            self.host.run_field_of_view(self.run_model, annotate=self.view_anno.isChecked())
        elif scope.startswith("layer:"):
            self.host.run_layer(self.run_model, scope[6:])
        else:
            self.host.run(self.run_model)

    def _cutoff_changed(self, *_):
        m = self.model
        if m is None or self._rebuilding or not self.is_phenotype():
            return
        m["cutoff"] = {"class": self.cutoff_class.currentText(), "at": int(round(self.cutoff_row.slider.value() * 5))}
        self._save()
        if self.host is not None and hasattr(self.host, "preview_refresh"):
            self.host.preview_refresh()

    def _show_cutoff(self, m):
        """The two-class phenotyper's cut-off controls, as the model has them (the second class at 50 % at first,
        which is the likelier class)."""
        names = [c["name"] for c in m.get("classes") or []]
        self.cutoff_class.blockSignals(True)
        self.cutoff_class.clear()
        self.cutoff_class.addItems(names)
        c = m.get("cutoff") or {}
        cls = c.get("class") if c.get("class") in names else names[-1] if names else ""
        self.cutoff_class.setCurrentText(cls)
        self.cutoff_class.blockSignals(False)
        self.cutoff_row.slider.blockSignals(True)
        self.cutoff_row.slider.setValue(int(round(float(c.get("at", 50)) / 5)))
        self.cutoff_row._changed(self.cutoff_row.slider.value())
        self.cutoff_row.slider.blockSignals(False)

    def _dist_changed(self, um):
        m = self.run_model
        if m is None or self._rebuilding or m.get("kind") != "cells":
            return
        m["min_dist"] = round(float(um), 1)
        self._save()
        if self.host is not None and hasattr(self.host, "preview_refresh"):
            self.host.preview_refresh()

    def _detail_changed(self, *_):
        """How finely the open phenotyper looks for nuclei."""
        m = self.run_model
        if m is None or self._rebuilding:
            return
        if self.is_phenotype():
            m["nucleus_mpp"] = self.detail.currentData()
            self._save()
            self._refresh_run_target()
            if hasattr(self.host, "preview_refresh"):
                self.host.preview_refresh()

    def show_detector_settings(self):
        """The detail and least distance as what Run would use has them."""
        from . import nuclei
        m = self.run_model
        find = m is not None and m.get("kind") == "cells"
        phen = self.is_phenotype()
        self.det_dist.setVisible(find)
        self.detail_box.setVisible(phen)
        if find or phen:
            um = nuclei.model_mpp(m) if find else m.get("nucleus_mpp") or nuclei.DETAILS[0][1]
            self.detail.setCurrentIndex(max(0, self.detail.findData(um)))
        if find:
            self.det_dist.slider.blockSignals(True)
            self.det_dist.slider.setValue(int(round(float(m.get("min_dist") or 0) / self.det_dist.step)))
            self.det_dist.slider.blockSignals(False)
            self.det_dist.val.setText(f"{m['min_dist']:.1f} µm" if m.get("min_dist") else "Off")

    def _show_detector(self, m):
        """The sections and controls as this type of model needs them."""
        from . import nuclei
        cells = m is not None and m.get("kind") == "cells"
        self.show_detector_settings()
        self.add_slide_btn.setVisible(cells)
        self.slide_list.setColumnHidden(2, not cells)
        for s in self.sections[:3]:                          # Classes, Slides, Train
            s.setVisible(m is not None and not (cells and s is self.sections[0]))
        phen = self.is_phenotype()
        self.res_settings.setVisible(not phen and not cells)
        self.area_settings.setVisible(not phen and not cells)
        self.min_area_note.setVisible(not phen and not cells)
        self.run_btn.setText("Find nuclei on this slide" if cells else "Run on this slide")
        if not cells:
            return
        key = m.get("detector") or nuclei.DEFAULT
        d = nuclei.BY_KEY.get(key, nuclei.BY_KEY[nuclei.DEFAULT])
        self.type_label.setText(f"Starts from {d['name']}")
        own = nuclei.model_mpp(m)
        self.type_label.setToolTip(f"{d['about']}, {own:g} µm/px\nLicense: {d['licence']}\n{d.get('credits', '')}")

    def _rebuild(self):
        self._rebuilding = True
        m = self.model
        has = m is not None
        if not self._busy:
            for widget, value in zip((self.run_status, self.use_status),
                                     self._model_status.get(self._model_key(m), (("", ""), ("", "")))):
                widget.setText(*value)
                widget.setVisible(bool(value[0]))
        self.empty_box.setVisible(not has and not self._choosing)
        self.choose_box.setVisible(not has and self._choosing)
        self.model_box.setVisible(has)
        for s in self.sections:
            s.setVisible(has)
        if not has:
            self._show_detector(None)
        for i in range(self.col.count()):                 # the hairlines between sections show with them
            w = self.col.itemAt(i).widget()
            if w is not None and w not in self.sections and w.objectName() == "divider":
                w.setVisible(has)
        if has and self.name_edit.isReadOnly():
            self.name_edit.show_name(m["name"])
        if not has:
            self._summary, self._links = [], []
            self._rebuilding = False
            self._refresh_state()
            return
        kind_name = self._type_name(m.get("kind", "quick"))
        self.type_label.setText("" if kind_name.casefold() in m["name"].casefold() else kind_name)   # (said once)
        self.type_label.setToolTip("")
        self._show_detector(m)
        if m.get("kind") == "cells":
            self._links = []
            self._rebuild_detector(m)
            self._show_validation(m)
            self.curve.set_curve(m.get("curve"))
            self._show_metrics()
            self._rebuilding = False
            self._update_validation_hint()
            self._refresh_state()
            self._fold_done()
            return
        phen = self.is_phenotype()
        names = [c["name"] for c in m["classes"]]
        if phen:
            self._show_cutoff(m)
        if phen:
            self._links = []
            found, summ = self._phenotype_summary(names)
        else:
            cat = self.host.layer_catalog() if self.host else []
            self._links = self._resolve(m, cat)
            found = self._candidates(cat, self._links)
            summ = (self.host.label_summary(found, self._links) if self.host and found and names
                    else [[0.0] * len(names) for _ in found])
        amount = (lambda count: f"{count:,} labeled") if phen else _mm2_text
        ex = set(m.get("excluded") or [])
        keys = [self.host.slide_key(s) for s in found] if self.host else []
        self._summary = list(zip(found, keys, summ))
        used = [a for k, a in zip(keys, summ) if k not in ex]
        per_class = [sum(a[i] for a in used) for i in range(len(names))]
        n_slides = [sum(1 for a in used if a[i] > 0) for i in range(len(names))]

        # classes
        self.class_list.blockSignals(True)
        self.class_list.clear()
        for ci, c in enumerate(m["classes"]):
            auto = c.get("auto", True)
            if per_class[ci] > 0:
                meta = f"{per_class[ci]:,} cells" if phen else amount(per_class[ci])
            else:
                meta = "⚠ None"          # (short: the name gets the width; the tooltip says why)
            it = QTreeWidgetItem(self.class_list, [c["name"], meta, ""])
            it.setIcon(0, swatch_icon(c["color"], 12))
            it.setData(0, Qt.UserRole, ci)
            it.setFlags(it.flags() | Qt.ItemIsEditable)
            it.setForeground(1, QColor(theme.TEXT_DIM if per_class[ci] > 0 else theme.WARN))
            it.setTextAlignment(1, Qt.AlignRight | Qt.AlignVCenter)
            if phen:
                tip = f"Learns from cells painted '{c['name']}' on the ticked slides"
            else:
                nl = len(self._links[ci])
                tip = (f"Learns from every layer named '{c['name']}' ({nl} now)" if auto else
                       f"Learns from {nl} layer{'s' if nl != 1 else ''} chosen by hand")
                if per_class[ci] <= 0:
                    tip += (f"\nNothing is labeled with it yet: draw areas in a layer named '{c['name']}' (Label tab)"
                            if auto else "\nNone of its layers has labeled areas on the ticked slides")
            tip = f"{c['name']}: {n_slides[ci]} included slide entries\n{tip}"
            it.setToolTip(0, tip)
            it.setToolTip(1, tip)
            b = QToolButton()
            b.setObjectName("rowButton")
            b.setIcon(icons.icon("more", 14, theme.TEXT_FAINT, hover_color=theme.TEXT))
            b.setToolTip("Rename, color, remove" if phen else "Layers, rename, color, remove")
            b.setFixedSize(24, 24)
            b.clicked.connect(lambda _c=False, ci=ci, b=b: self._class_more(ci, b))
            self.class_list.setItemWidget(it, 2, b)
        self.class_list.blockSignals(False)
        self.class_list.setVisible(bool(m["classes"]))
        _fit_rows(self.class_list)
        self.class_hint.setText("" if m["classes"] else "Use + to import painted cell classes" if phen else
                                "Add classes with +, e.g. Tumor, Stroma")
        self.class_hint.setVisible(bool(self.class_hint.text()))

        # slides
        self.slide_list.blockSignals(True)
        self.slide_list.clear()
        for s, k, areas in self._summary:
            tot = sum(areas)
            name = f"Copy: {s.name}" if getattr(s, "copy_of", None) else s.name
            it = QTreeWidgetItem(self.slide_list, [name, amount(tot) if tot > 0 else "⚠ None"])
            it.setData(0, Qt.UserRole, s)
            it.setFlags((it.flags() | Qt.ItemIsUserCheckable) & ~Qt.ItemIsEditable)
            it.setCheckState(0, Qt.Unchecked if k in ex else Qt.Checked)
            col = theme.TEXT_FAINT if k in ex else theme.TEXT_DIM if tot > 0 else theme.WARN
            it.setForeground(1, QColor(col))
            if k in ex:
                it.setForeground(0, QColor(theme.TEXT_FAINT))
            it.setTextAlignment(1, Qt.AlignRight | Qt.AlignVCenter)
            parts = [f"{names[i]}: {amount(a)}" for i, a in enumerate(areas) if a > 0]
            it.setToolTip(0, s.name + (f"\nSource: {s.path}" if getattr(s, "path", None) else "") + ("\n" + "\n".join(parts) if parts else "") +
                          ("\nLeft out: tick it to use it again" if k in ex else "\nUntick (or Delete) to leave it out"))
        self.slide_list.blockSignals(False)
        self.slide_list.setVisible(bool(self._summary))
        _fit_rows(self.slide_list, most=8)
        n_in = sum(1 for k in keys if k not in ex)
        self.slide_badge.setText(f"{n_in} of {len(keys)}" if n_in != len(keys) else str(n_in))
        from .tissue_model import source_image
        unique = len({source_image(slide) for slide, key, _ in self._summary if key not in ex})
        if not m["classes"]:
            hint = "Slides with labeled cells show here" if phen else "Slides with these layers show here"
        elif not found:
            hint = "No labeled cells match the model's classes" if phen else "No slides with these layers yet"
        else:
            hint = f"{unique} distinct image{'s' if unique != 1 else ''} in {n_in} selected entries"
        self.slide_hint.setText(hint)
        self.slide_hint.setVisible(bool(hint))

        # settings and results
        i = self.res_combo.findData(float(m.get("mpp", 2.0)))
        self.res_combo.setCurrentIndex(max(0, i))
        self._show_validation(m)
        self.min_area.setValue(int(round(float(m.get("min_area") or 0))))
        self._show_min_area_note()
        self.show_computer()
        self.curve.set_curve(m.get("curve"))

        self._show_metrics()
        self._rebuilding = False
        self._update_validation_hint()
        self._refresh_state()
        self._fold_done()

    def _fold_done(self):
        """What each folded step says of itself; and, as a model opens, the steps that are done fold, so the next one
        to do is right there. After that they stay as the person leaves them."""
        m = self.model
        names = ", ".join(c["name"] for c in m["classes"])
        self.classes_step.set_summary(names or "None yet")
        ex = set(m.get("excluded") or [])
        n_in, n = sum(k not in ex for _s, k, _a in self._summary), len(self._summary)
        self.slides_step.set_summary(f"{n_in} slide{'s' if n_in != 1 else ''}" if n_in == n else f"{n_in} of {n} slides")
        trained = bool(m.get("trained") and m.get("head") is not None)
        met = m.get("metrics") or {}
        score = met.get("accuracy")
        self.train_step.set_summary("Not trained" if not trained else "Needs retraining" if m.get("stale") else
                                    f"Validation {score * 100:.0f}%" if score is not None else "Trained")
        if self._folded_for is m:
            return
        self._folded_for = m
        labels_ok = not [w for w in self._needs() if w != training_tools.missing()]
        self.classes_step.set_open(not (labels_ok or trained))
        self.slides_step.set_open(not (labels_ok or trained))
        self.train_step.set_open(not trained or bool(m.get("stale")) or self._training_now())
        self.run_step.set_open(True)

    def _training_now(self):
        """The open model is being trained."""
        return self._busy and not self._run_busy and self._model_key(self._status_model) == self._model_key(self.model)
    def _show_validation(self, m):
        self.val_row.setVisible(m.get("val_mode", "areas") != "off")
        self.val_row.slider.setValue(int(round(float(m.get("val_share", 20)) / self.val_row.step)))
        index = self.val_mode.findData(m.get("val_mode", "areas"))
        self.val_mode.setCurrentIndex(index if index >= 0 else self.val_mode.findData("areas"))

    def _update_validation_hint(self):
        m = self.model
        note = ""
        tip = ""
        if m is not None and self._missing() is None:
            from .tissue_model import source_image, whole_slide_holdout
            mode = m.get("val_mode", "areas")
            if mode == "off":
                note = "Validation off"
            elif self.trains_detector():
                ex = set(m.get("excluded") or [])
                split, n_train, n_held = self.host.dot_split(
                    m, [q for q, (_s, k, _n) in zip(self._sources, self._summary) if k not in ex])
                note = (f"{n_train:,} training dots, {n_held:,} held-out dots" if split.checked else
                        f"{split.how}. Start asks to train without a check")
            elif self.is_phenotype() and hasattr(self.host, "phenotype_validation"):
                train, valid, reason = self.host.phenotype_validation(m)
                if not valid:
                    note = f"{reason}. Start asks to train without a check"
                else:
                    n_train, n_valid = (sum(len(y) for _, _, _, y in split) for split in (train, valid))
                    note = f"{n_train:,} training dots, {n_valid:,} held-out dots before sampling"
                    support = [", ".join(f"{c['name']}: {sum(labels.count(c['name']) for _, _, _, labels in split):,}"
                                         for c in m["classes"]) for split in (train, valid)]
                    tip = f"Training: {support[0]}\nValidation: {support[1]}"
            elif mode == "slides":
                grouped = {}
                excluded = set(m.get("excluded", []))
                for slide, key, row in self._summary:
                    if key not in excluded:
                        src = source_image(slide)
                        grouped[src] = grouped.get(src, np.zeros(len(row))) + row
                held = whole_slide_holdout(list(grouped.values()), m.get("val_share", 20) / 100)
                note = (f"{len(grouped) - len(held)} training images, {len(held)} held-out images" if held else
                        "No whole-slide split. Start asks to train without a check")
        self.validation_hint.setText(note)
        self.validation_hint.setToolTip(tip)
        self.validation_hint.setVisible(bool(note))

    def _show_metrics(self):
        m = self.model
        met = (m or {}).get("metrics") or {}
        if met.get("plain"):                              # a detector: against the one it started from
            p = met["plain"]
            at = f" at {met['mpp']:g} µm/px" if met.get("mpp") else ""
            said = lambda q: f"{q['recall'] * 100:.0f}% of the cells found, {q['precision'] * 100:.0f}% of the finds right"
            self.metrics.setText(f"Score {met['f1'] * 100:.0f}% (InstanSeg alone {p['f1'] * 100:.0f}%)",
                                 f"On {met['held_dots']:,} held-out dots\nTrained: {said(met)}\nInstanSeg alone{at}: {said(p)}")
            self.metrics.show()
            return
        if met and met.get("accuracy") is None:
            self.metrics.setText("No held-out score", met.get("validated_on", ""))
            self.metrics.show()
            return
        if not met.get("recall"):
            acc = met.get("accuracy")
            self.metrics.setText(f"{acc * 100:.1f}%" if acc is not None else "",
                                 f"{acc * 100:.1f}% correct on data kept back to check it" if acc is not None else "")
            self.metrics.setVisible(acc is not None)
            return
        names = [c["name"] for c in m["classes"]]
        per = ", ".join(f"{n} {r * 100:.0f}%" for n, r in zip(names, met["recall"]) if r is not None)
        self.metrics.setText(f"{met['accuracy'] * 100:.1f}% ({per})",
                             f"{met['accuracy'] * 100:.1f}% correct on data kept back to check it "
                             f"({met.get('validated_on', 'held-out data')}), per class: {per}")
        self.metrics.show()

    def _missing(self):
        """Why the model can't train yet (None when it can)."""
        return (self._needs() or [None])[0]

    def _needs(self):
        """Everything the model still needs before it can train: what this computer needs, then its labels."""
        m = self.model
        if m is None:
            return ["Make a model first"]
        need = training_tools.missing() if m.get("kind") in training_tools.KINDS else None
        return [w for w in (need, self._labels_missing()) if w]

    def _labels_missing(self):
        """What the model's classes and slides still need, or None."""
        m = self.model
        phen = self.is_phenotype()
        if self.trains_detector():
            from .nucleus_training import MIN_DOTS
            ex = set(m.get("excluded") or [])
            used = [n for _s, k, (n,) in self._summary if k not in ex]
            if not self._summary:
                return "Add a slide first"
            if not used:
                return "Tick at least one slide"
            return (None if sum(used) >= MIN_DOTS else
                    f"Needs at least {MIN_DOTS} dots inside the checked areas ({sum(used)} now)")
        if len(m["classes"]) < 2:
            return "Import at least two painted classes" if phen else "Add at least two classes"
        if not self._summary:
            return ("Paint cells in the model's classes first" if phen else
                    "Label areas with the classes' names first (Label tab)")
        ex = set(m.get("excluded") or [])
        used = [a for _s, k, a in self._summary if k not in ex]
        if not used:
            return "Tick at least one slide"
        per_class = [sum(a[i] for a in used) for i in range(len(m["classes"]))]
        if phen:
            from .cells import MAX_MODEL_CLASSES
            if len(per_class) > MAX_MODEL_CLASSES:
                return f"Use at most {MAX_MODEL_CLASSES} cell classes"
            return "Each class needs at least two labeled cells" if min(per_class) < 2 else None
        if sum(1 for a in per_class if a > 0) < 2:
            return "At least two classes need labeled areas on the ticked slides"
        return None

    def _refresh_state(self):
        m = self.model
        busy = self._busy
        if self.models_window is not None and self.models_window.isVisible():
            self.models_window.refresh_soon()
        self.open_btn.setEnabled(bool(self.models) and not busy)
        self.open_btn.setToolTip("Open a model\nBrowse and manage your models" if self.models else "Open a model\nNone saved yet")
        self.new_btn.setEnabled(not busy)
        needs = self._needs()
        miss = needs[0] if needs else None
        need_tools = m is not None and m.get("kind") in training_tools.KINDS and training_tools.missing() is not None
        self.tools_box.show_for(m.get("kind") if m is not None else None, bool(m and m.get("trained")))
        if self._choosing and m is None:
            self._show_types()
        cells = m is not None and m.get("kind") == "cells"
        if cells:
            from . import nuclei
            here = nuclei.available(m.get("detector") or nuclei.DEFAULT) is not None
        if m is None:
            text, obj = "", "badge"
        elif busy:
            text, obj = "Working", "badgeAccent"
            if self._run_busy and self._model_key(self._status_model) != self._model_key(m):
                text = "Another model running"
        elif cells and not (here and m.get("trained")):
            text, obj = ("Ready", "badgeOk") if here else ("Not on this computer", "badgeWarn")
        elif m.get("trained") and m.get("stale"):
            text, obj = "Needs retraining", "badgeWarn"
        elif m.get("trained"):
            text, obj = "Trained", "badgeOk"
        elif need_tools:
            text = "Setting up" if self.tools_box.job is not None else "Needs setup"
            obj = "badgeAccent" if self.tools_box.job is not None else "badgeWarn"
            if not training_tools.nvidia():
                text = "Can't train here"
        else:
            text, obj = "Not trained", "badgeWarn"
        self.status.setText(text)
        self.status.setToolTip("Changed since training"
                               if m and m.get("stale") else "")
        self.status.setVisible(bool(text))
        self.status.setObjectName(obj)
        self.status.style().unpolish(self.status)
        self.status.style().polish(self.status)
        trained_ok = bool(m and m.get("trained") and m.get("head") is not None)
        training = busy and not self._run_busy
        self.train_btn.setText("Stop" if training else "Train again" if trained_ok else "Start training")
        next_is_run = trained_ok and not m.get("stale") and not training          # the one filled button: what comes next
        _set_primary(self.train_btn, not next_is_run)
        _set_primary(self.run_btn, next_is_run or cells)
        col = theme.TEXT_DIM if next_is_run else theme.ACCENT_TEXT
        self.train_btn.setIcon(icons.icon("square" if training else "play", 16, col, theme.TEXT if next_is_run else col))
        col = theme.ACCENT_TEXT if next_is_run or cells else theme.TEXT_DIM
        self.run_btn.setIcon(icons.icon("square" if self._run_busy else "play", 16, col, col))
        phen = self.is_phenotype()
        self.train_btn.setToolTip(("Stop after this epoch" if phen or cells else "Stop and keep what it has learned")
                                  if training else "Train again\nFrom scratch" if trained_ok else "Start training\nLearns from your labels")
        self.train_btn.setEnabled(not self._startup_cancelling and
                                  (training or (not busy and m is not None and miss is None)))
        self.train_btn.setEnabled(self.train_btn.isEnabled() and not self._stopping)
        if self._stopping:
            self.train_btn.setText("Canceling…" if self._startup_cancelling else "Stopping…")
        why_not = self._continue_why_not()
        self.continue_btn.setVisible(trained_ok and not busy and not cells)      # (it always starts from InstanSeg)
        self.continue_btn.setEnabled(why_not is None and miss is None)
        self.continue_btn.setToolTip("Continue training\nFrom where it stopped, if it hasn't converged"
                                     if why_not is None else f"Continue training\n{why_not}")
        self.unsure_box.setText("Shade unsure nuclei" if phen else "Shade unsure areas")
        self.unsure_box.setVisible(m is not None and not self.is_ready_made())
        runs = trained_ok or cells or (self._run_busy and m is not None)
        self.run_step.setVisible(m is not None and (runs or self._training_now()))       # (nothing to run before that)
        self.run_box.setVisible(runs)
        self.back_btn.setEnabled(not busy)
        self.back_btn.setToolTip("Back\nWait for it to finish, or stop it" if busy else "Back\nThe model is saved")
        cont = self._continue_why_not()
        trained_now = bool(m and m.get("trained") and m.get("head") is not None)
        said = "\n".join(needs) if m is not None else ""
        self.ready_hint.setText("" if busy else said or (f"Can't continue: {cont[0].lower()}{cont[1:]}"
                                                          if trained_now and cont and not cells else ""))
        self.ready_hint.setToolTip(self.ready_hint.text())
        self.ready_hint.setVisible(bool(self.ready_hint.text()))
        trained = bool(m and m.get("trained") and m.get("head") is not None)
        slide = self.host.active_slide() if self.host else None
        # (while a model trains, a run asked for waits in the job queue for it to end)
        self.run_btn.setEnabled(self._run_busy or (trained and slide is not None))
        self.run_btn.setText("Stop" if self._run_busy else "Run on this slide")
        self.run_btn.setToolTip("Stop running it" if self._run_busy else "Train the model first" if not trained
                                else "Open a slide first" if slide is None else "Run on the open slide")
        if phen and not self._run_busy:
            self.run_btn.setText("Classify nuclei on this slide")
            self.run_btn.setToolTip("Classify nuclei\nEvery nucleus. Results in Review" if trained and slide else
                                    "Train the model first" if not trained else "Open a slide first")
        if cells:
            self.run_btn.setText("Stop" if self._run_busy else "Find nuclei on this slide")
            self.run_btn.setEnabled(self._run_busy or (here and slide is not None))
            self.run_btn.setToolTip("Find nuclei\nNew dots in Label > Cells" if here and slide is not None else
                                    "Open a slide first" if here else "This detector isn't on this computer")
        self._fill_scopes()
        self.run_scope.setEnabled(slide is not None and not self._run_busy)
        self.cutoff_box.setVisible(phen and len(m.get("classes") or []) == 2)
        self.cutoff_box.setEnabled(not self._run_busy)
        self.detail_box.setEnabled(not self._run_busy)
        self.val_row.setVisible(m is not None and m.get("val_mode", "areas") != "off")
        self._refresh_run_target()
        scope = str(self.run_scope.currentData())
        if scope != "slide" and not self._run_busy:
            where = "in view" if scope == "view" else "in layer"
            self.run_btn.setText(f"Find nuclei {where}" if cells else f"Classify nuclei {where}" if phen
                                 else "Run on field of view" if scope == "view" else "Run in layer")
            if self.run_btn.isEnabled():
                self.run_btn.setToolTip("Only the part of the slide in view" if scope == "view" else
                                        "Only inside the layer's shapes")
        for w in (self.add_class_btn, self.add_slide_btn, self.slide_list, self.res_settings, self.val_mode, self.val_row,
                  self.area_settings, self.more_btn, self.class_list):
            w.setEnabled(not busy)
        if self.host is not None and hasattr(self.host, "preview_refresh"):
            self.host.preview_refresh()                 # the Live Preview shows the open model

    def _show_types(self):
        """The choose-one page: how long each type takes, or what this computer still needs for it."""
        for kind, card in self.cards.items():
            if kind not in training_tools.KINDS or training_tools.ready():
                card.say(self.ABOUT[kind][1])
            elif not training_tools.nvidia():
                card.say(training_tools.missing(), enabled=False)
            elif self.tools_box.job is not None:
                card.say("One-time setup is running")
            else:
                card.say(f"Needs a one-time {training_tools.DOWNLOAD_GB:g} GB download", warn=True)

    def _refresh_run_target(self):
        self.view_anno.setVisible(self.run_scope.currentData() == "view")
        self.view_anno.setEnabled(self.run_scope.isEnabled())
        m = self.run_model
        slide = self.host.active_slide() if m is not None and self.host else None
        target = ""
        if slide is not None:
            scope = str(self.run_scope.currentData())
            region = (self.host.view_region() if scope == "view" else
                      self.host.layer_area(scope[6:]) if scope.startswith("layer:") else None)
            target = (f"Entire viewport: {slide.name}" if scope == "view" else
                      f"Layer {scope[6:]}: {slide.name}" if scope.startswith("layer:") else slide.name)
            if self.classifies_nuclei():
                target += f"\n{self.host.describe_nucleus_input(slide, region, m)}"
                if not self._run_busy:
                    ready = bool(m.get("trained") and m.get("head") is not None)
                    self.run_btn.setEnabled(ready and (scope == "slide" or region is not None))
        if (slide is not None and m.get("kind") != "cells"          # why Run is grayed out
                and not (m.get("trained") and m.get("head") is not None)):
            target += "\nTrain the model first"
        self.run_target.setText(target)
        self.run_target.setVisible(bool(target))
        win = getattr(self.host, "w", None)
        if hasattr(win, "_show_run_scope"):
            win._show_run_scope()

    # ---------------------------------------------------------- train / run
    def _train_clicked(self):
        """Start training (again, from scratch), or stop it and keep what it has learned."""
        if self._busy:
            self._stopping = True
            self._startup_cancelling = bool(self.host and self.host.finish_now())
            self.train_btn.setEnabled(False)
            self.train_btn.setText("Canceling…" if self._startup_cancelling else "Stopping…")
            self.run_status.setText("Canceling…" if self._startup_cancelling else "Stopping, saving the fit…")
            self.run_status.show()
            self.progress.hide()
            return
        if self.host and self.model:
            self.host.train(self.model)

    def _continue_clicked(self):
        if self.host and self.model and not self._busy:
            self.host.train(self.model, resume=True)

    def _continue_why_not(self):
        """Why the open model can't continue training (None when it can)."""
        m = self.model
        if not (m and m.get("trained") and m.get("head") is not None):
            return "Train it first"
        if m.get("stale"):
            return "Classes or settings changed since training: train again"
        if m.get("kind") == "deep" and "state" not in m["head"]:
            return "Trained before this was possible: train again"
        return None

    def show_curve(self, cv):
        """A live curve point from training."""
        self.curve.set_curve(cv)

    @staticmethod
    def _model_key(model):
        if model is None or model.get("builtin"):
            return "builtin"
        return model.get("id") or id(model)

    def _remember_status(self, text, tip, run, model=None):
        key = self._model_key(self.model if model is None else model)
        if key is None:
            return False
        pair = self._model_status.setdefault(key, [("", ""), ("", "")])
        pair[int(run)] = (text, tip)
        return key == self._model_key(self.model)

    def set_busy(self, on, text="", tip="", run=False, model=None):
        """Training (its bar and line in the Train section) or, with `run`, running the model on the slide (its bar
        and line under the Run button) starts (`on`) or ends."""
        if text and text not in ("Starting…",):
            sessionlog.log("message", f"Train tab: {text}")
        self._busy = on
        run = run or (not on and self._run_busy)
        if on:
            self._status_model = model if model is not None else self.model
            if self._training_now() and not run:
                self.classes_step.set_open(False)
                self.slides_step.set_open(False)
                self.train_step.set_open(True)
        visible = self._remember_status(text, tip, run, self._status_model)
        if not on:
            self._startup_cancelling = self._stopping = False
            self._status_model = None
        if run:
            self._run_busy = on
            self.run_progress.setVisible(on)
            self.run_progress.setValue(0)
            if visible:
                self.use_status.setText(text, tip)
                self.use_status.setVisible(bool(text))
        else:
            self.progress.setVisible(on)
            self.progress.setValue(0)
            self.set_stage("")
            if visible:
                self.run_status.setText(text, tip)
                self.run_status.setVisible(bool(text))
        self._refresh_state()

    def set_stage(self, stage):
        """The training bar's stage: "validation" (red: reading the areas it is checked on), then "training" (gray,
        starting over: reading the tiles it learns from)."""
        self.progress.setProperty("stage", stage)
        self.progress.style().unpolish(self.progress)
        self.progress.style().polish(self.progress)
        self.progress.setValue(0)

    def say(self, text, tip="", model=None):
        """What running the model or making a layer did (under those buttons): one line; `tip`: the details."""
        if text:
            sessionlog.log("message", f"Train tab: {text}" + (f" ({tip})" if tip else ""))
        if self._remember_status(text, tip, True, model):
            self.use_status.setText(text, tip)
            self.use_status.setVisible(bool(text))

    def set_progress(self, text, frac):
        if self._stopping or self._model_key(self._status_model) != self._model_key(self.model):
            return
        if self._run_busy:                                   # running it on the slide: under the Run button
            self.use_status.setText(text)
            self.use_status.setVisible(True)
            self.run_progress.setVisible(frac >= 0)
            self.run_progress.setValue(int(max(0.0, min(1.0, frac)) * 1000))
            return
        self.run_status.setText(text)
        self.run_status.setVisible(True)
        self.progress.setVisible(self._busy and frac >= 0)            # (no end in sight: no bar)
        self.progress.setValue(int(max(0.0, min(1.0, frac)) * 1000))
