"""The Label tab: annotation layers, the shapes table and cell classes."""

from pathlib import Path

import numpy as np

from PySide6.QtCore import (QAbstractTableModel, QEvent, QItemSelection, QItemSelectionModel, QModelIndex, QPoint, QRect,
                            QTimer, Qt, Signal)
from PySide6.QtGui import QColor, QFont, QFontMetrics, QIcon, QKeySequence, QShortcut
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QComboBox, QHBoxLayout, QHeaderView, QMenu, QSplitter, QStyle,
                               QStyleOptionViewItem, QStyledItemDelegate, QTableView, QToolButton, QTreeWidget,
                               QTreeWidgetItem, QVBoxLayout, QWidget)

from . import annotations, chrome, dialogs, icons, shapestats, theme, widgets
from .cells import UNASSIGNED, UNASSIGNED_COLOR, UNASSIGNED_NAME
from .widgets import _list_tree, _panel_header, dot_icon, label, swatch_icon


# ================================================================ right panel tabs
LAYER_COLORS = annotations.LAYER_COLORS


COLUMNS_KEY = "label/columns"           # the table's columns, kept between slides and sessions (QSettings)


def saved_columns():
    """The columns chosen for the Label tab's table (shapestats keys), or the default two."""
    v = dialogs.settings().value(COLUMNS_KEY, None)
    if v is None:
        return list(shapestats.DEFAULT)
    keys = [k for k in str(v).split(",") if k in shapestats.BY_KEY]
    return [k for k in shapestats.KEYS if k in keys]           # ("-" or nothing known: no column but #)


class AnnoModel(QAbstractTableModel):
    """The active layer's annotations for the Label tab's table: one row per shape (its number, then the numbers the
    user chose: area and perimeter to start with, see shapestats), sortable by any column. The table asks only for
    the rows on screen, and a change re-reads a few NumPy columns, so drawing one more shape costs the same with 30
    or 3,000 on the layer (before, every edit made all the table's cells again and sorted them in Python: 0.6 s at
    3,000). Only the chosen numbers are worked out."""
    ANNO = Qt.UserRole + 1             # role: the row's annotation index in the layer
    KEY = Qt.UserRole                  # role: the value the column sorts by

    def __init__(self, tab):
        super().__init__()
        self.tab = tab
        self.layer = None
        self.cols = list(shapestats.DEFAULT)     # the shapestats keys after "#", in table order
        self.order = np.zeros(0, np.int64)       # row -> annotation index, in display order
        self.row_of = np.zeros(0, np.int64)      # annotation index -> row
        self.raw = {}                            # key -> the numbers in slide px (px²), one per annotation
        self.txt = {}                            # key -> the same as shown (µm, µm², or px)
        self.wid = {}                            # key -> widest whole-number part and decimals part (decimal alignment)
        self._feret = {}                         # the Feret diameters already worked out (shapestats)
        self.sort_col, self.sort_order = 0, Qt.AscendingOrder
        # which annotations are selected, kept here from the selection model's change notices: asking Qt
        # for the selected rows is slow when they are thousands of separate pieces (1.6 s for 10,000)
        self.selected = np.zeros(0, bool)

    # (the area column's numbers, as the first version of the table had them)
    @property
    def int_w(self):
        return self.wid.get("area", ("0", ""))[0]

    @property
    def frac_w(self):
        return self.wid.get("area", ("0", ""))[1]

    def col_widths(self, col):
        return self.wid.get(self.cols[col - 1], ("0", "")) if 0 < col <= len(self.cols) else ("0", "")

    def _um(self):
        doc = self.tab.doc
        return bool(doc is not None and doc.mpp)

    def note_selection(self, selected, deselected):
        """The view's selection changed (QItemSelectionModel.selectionChanged)."""
        for rng, on in ((deselected, False), (selected, True)):
            for r in rng:
                top, bottom = r.top(), min(r.bottom(), len(self.order) - 1)
                if bottom >= top:
                    self.selected[self.order[top:bottom + 1]] = on

    def set_columns(self, keys):
        """Show these numbers (shapestats keys), in the table's fixed order; the sort follows its column if it's
        still there, else goes back to the number."""
        keys = [k for k in shapestats.KEYS if k in set(keys)]
        was = self.cols[self.sort_col - 1] if 0 < self.sort_col <= len(self.cols) else None
        self.cols = keys
        self.sort_col = 1 + keys.index(was) if was in keys else 0
        self.refresh(self.layer)

    def refresh(self, layer):
        """Show `layer`'s annotations (None: none). The selection is cleared, as before."""
        self.beginResetModel()
        self.layer = layer
        annos = layer.annos if layer is not None else []
        self.selected = np.zeros(len(annos), bool)
        doc = self.tab.doc
        mpp = doc.mpp if doc is not None else None
        um = self._um()
        got = shapestats.compute([a.geom for a in annos], self.cols, self._feret)
        if len(self._feret) > 2 * len(annos) + 1000:               # (shapes edited away: forget their numbers)
            keep = {id(a.geom) for a in annos}
            self._feret = {k: v for k, v in self._feret.items() if k in keep}
        self.raw, self.txt, self.wid = {}, {}, {}
        for k in self.cols:
            st = shapestats.BY_KEY[k]
            self.raw[k] = got[k]
            self.txt[k] = [shapestats.text(st, v, um) for v in (got[k] * shapestats.scale(st, mpp)).tolist()]
            parts = [t.partition(".") for t in self.txt[k]]
            self.wid[k] = (max((p[0] for p in parts), key=len, default="0"),
                           max((p[1] + p[2] for p in parts), key=len, default=""))
        self._order(len(annos))
        self.endResetModel()

    def _order(self, n=None):
        n = len(self.order) if n is None else n
        idx = np.arange(n)
        key = idx
        if 0 < self.sort_col <= len(self.cols):
            key = np.nan_to_num(self.raw[self.cols[self.sort_col - 1]], nan=-1.0)
        order = np.lexsort((idx, key)) if n else idx
        if self.sort_order == Qt.DescendingOrder:
            order = order[::-1]
        self.order = order.astype(np.int64)
        self.row_of = np.empty(n, np.int64)
        self.row_of[self.order] = np.arange(n)

    def sort(self, column, order=Qt.AscendingOrder):
        """Sort by a column, keeping the selection on the same shapes."""
        self.layoutAboutToBeChanged.emit()
        old = self.persistentIndexList()
        anno_of = [(int(self.order[i.row()]), i.column()) if i.isValid() and i.row() < len(self.order) else None
                   for i in old]
        self.sort_col, self.sort_order = column, order
        self._order()
        self.changePersistentIndexList(old, [self.index(int(self.row_of[a]), c) if a is not None else QModelIndex()
                                             for a, c in (x or (None, 0) for x in anno_of)])
        self.layoutChanged.emit()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.order)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else 1 + len(self.cols)

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if orientation != Qt.Horizontal:
            return None
        if role == Qt.DisplayRole:
            if section == 0:
                return "#"
            return shapestats.head(shapestats.BY_KEY[self.cols[section - 1]], self._um())
        if role == Qt.TextAlignmentRole and section > 0:
            return int(Qt.AlignCenter)
        if role == Qt.ToolTipRole and section > 0:
            st = shapestats.BY_KEY[self.cols[section - 1]]
            return f"{st.name}\n{st.tip}"
        return None

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid() or index.row() >= len(self.order):
            return None
        ai = int(self.order[index.row()])
        col = index.column()
        if role == self.ANNO:
            return ai
        key = self.cols[col - 1] if col > 0 else None
        if role == self.KEY:
            return ai + 1 if col == 0 else float(self.raw[key][ai])
        if role == Qt.DisplayRole:
            return str(ai + 1) if col == 0 else self.txt[key][ai]
        if role == Qt.ForegroundRole:
            return QColor(theme.TEXT_FAINT if col == 0 else theme.TEXT)
        if role == Qt.TextAlignmentRole and col > 0:
            return int(Qt.AlignCenter)
        if role == Qt.ToolTipRole and col > 0 and self.layer is not None:
            st = shapestats.BY_KEY[key]
            u = shapestats.unit(st, self._um())
            val = f"{self.txt[key][ai]} {u}".strip()
            if key == "area":
                return f"{self.layer.annos[ai].kind.capitalize()}, {val}"
            return f"{st.name} {val}" + (" (holes included)" if key == "perim" else "")
        return None


class AreaDelegate(QStyledItemDelegate):
    """The number columns: numbers centered as a block in the column and lined up on the decimal point (the
    block is as wide as the widest whole-number part plus the widest decimals; digits all one width)."""

    def paint(self, p, option, index):
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        text = opt.text
        opt.text = ""                                  # background, hover and selection as usual; text below
        style = opt.widget.style() if opt.widget is not None else QApplication.style()
        style.drawControl(QStyle.CE_ItemViewItem, opt, p, opt.widget)
        m = index.model()
        f = QFont(opt.font)
        try:
            f.setFeature(QFont.Tag("tnum"), 1)         # tabular digits: every digit the same width
        except Exception:
            pass
        fm = QFontMetrics(f)
        whole, dot, frac = text.partition(".")
        int_w, frac_w = m.col_widths(index.column())
        iw, fw = fm.horizontalAdvance(int_w), fm.horizontalAdvance(frac_w)
        r = opt.rect
        anchor = round(r.center().x() - (iw + fw) / 2 + iw)     # where the decimal point goes
        col = index.data(Qt.ForegroundRole)
        p.save()
        p.setFont(f)
        p.setPen(QColor(theme.SELECTED_TEXT) if opt.state & QStyle.State_Selected else (col or QColor(theme.TEXT)))
        p.drawText(QRect(r.left(), r.top(), anchor - r.left(), r.height()), Qt.AlignRight | Qt.AlignVCenter, whole)
        if dot:
            p.drawText(QRect(anchor, r.top(), r.right() - anchor, r.height()), Qt.AlignLeft | Qt.AlignVCenter, dot + frac)
        p.restore()


class _Cell:
    """table.item(row, column) for code and tests written for the old QTableWidget."""

    def __init__(self, view, row, col):
        self.view, self.index = view, view.model().index(row, col)

    def text(self):
        return self.index.data(Qt.DisplayRole) or ""

    def data(self, role):
        return self.index.data(role)

    def icon(self):
        return QIcon()

    def isSelected(self):
        return self.view.selectionModel().isSelected(self.index)


class _Head:
    def __init__(self, text):
        self._t = text

    def text(self):
        return self._t


class AnnoTable(QTableView):
    """The Label tab's table (AnnoModel), with the few QTableWidget calls the rest of DIVA uses."""

    def item(self, row, col):
        return _Cell(self, row, col) if 0 <= row < self.model().rowCount() else None

    def rowCount(self):
        return self.model().rowCount()

    def horizontalHeaderItem(self, col):
        return _Head(self.model().headerData(col, Qt.Horizontal))

    def sortItems(self, col, order):
        self.model().sort(col, order)

    def scrollToItem(self, cell):
        self.scrollTo(cell.index)


class LabelTab(QWidget):
    """Label: the open slide's annotation layers (top) and cell classes (bottom), split like the database.

    The layers belong to an annotations.AnnotationDoc (one per slide, set with set_document); the
    viewer draws the same document, and both refresh when it changes."""
    message = Signal(str)
    selectionChanged = Signal(list)     # shapes of the selected rows, to outline in the viewer
    zoomRequested = Signal(object)      # "Zoom to annotation": its shape
    cellClassSelect = Signal(object)    # "Select its cells on the slide": a class number, or a list of them
    cellsSelectAll = Signal()           # Ctrl+A in the class list: every cell shown
    cellsImported = Signal(object, object, object)   # cells read from a file, whether shapes came too, an answer to fill in
    copyAligned = Signal(list)          # "Copy to aligned slides": [(layer, Annotation)]

    def __init__(self):
        super().__init__()
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        split = QSplitter(Qt.Vertical)
        split.setObjectName("dbSplit")
        split.setHandleWidth(1)
        split.setChildrenCollapsible(False)
        v.addWidget(split)
        self.split = split

        self.doc = None
        self.slide_open = False             # no slide open: the tab says so instead of showing empty controls
        self.cell_set = None                # the open slide's cells (cells.CellSet), or None
        self.cell_threshold = 0.0           # cells below this probability aren't counted
        self.make_cell_set = None           # set by the main window: makes an empty set for the open slide
        self.aligned = lambda: False        # set by the main window: whether the open slide is aligned with others

        # ---- annotations
        top = QWidget()
        tv = QVBoxLayout(top)
        tv.setContentsMargins(0, 0, 0, 0)
        tv.setSpacing(0)
        self.anno_count = label("0", "badge")
        head = _panel_header("ANNOTATIONS", self.anno_count, "plus", "New layer")
        head.button.clicked.connect(self.add_layer)
        tv.addWidget(head)
        controls = QVBoxLayout()
        controls.setContentsMargins(14, 10, 14, 8)
        controls.setSpacing(8)
        # the layer you are working on: full-width dropdown, layer options beside it
        self.layer_combo = QComboBox()
        self.layer_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.layer_combo.setMinimumContentsLength(5)
        self.layer_combo.setToolTip("Active layer\nNew annotations go here")
        self.layer_combo.activated.connect(self.set_active)
        self.layer_combo.setContextMenuPolicy(Qt.CustomContextMenu)
        self.layer_combo.customContextMenuRequested.connect(
            lambda pos: self._layer_menu(self.layer_combo.mapToGlobal(pos)))
        self.more_btn = QToolButton()
        self.more_btn.setObjectName("iconButton")
        self.more_btn.setIcon(icons.icon("more", 16))
        self.more_btn.setToolTip("Layer options")
        self.more_btn.clicked.connect(
            lambda: self._layer_menu(self.more_btn.mapToGlobal(QPoint(0, self.more_btn.height()))))
        self.layer_row = QWidget()
        lrow = QHBoxLayout(self.layer_row)
        lrow.setContentsMargins(0, 0, 0, 0)
        lrow.setSpacing(4)
        lrow.addWidget(self.layer_combo, 1)
        lrow.addWidget(self.more_btn)
        controls.addWidget(self.layer_row)
        self.layer_target = widgets.OneLine("dim")
        self.columns_btn = QToolButton()
        self.columns_btn.setObjectName("iconButton")
        self.columns_btn.setIcon(icons.icon("columns", 16))
        self.columns_btn.setToolTip("Table columns\nChoose what the table shows. Right-click a heading does the same")
        self.columns_btn.clicked.connect(
            lambda: self._columns_menu(self.columns_btn.mapToGlobal(QPoint(0, self.columns_btn.height()))))
        trow = QHBoxLayout()
        trow.setContentsMargins(0, 0, 0, 0)
        trow.setSpacing(4)
        trow.addWidget(self.layer_target, 1)
        trow.addWidget(self.columns_btn)
        controls.addLayout(trow)
        tv.addLayout(controls)
        self.anno_head = head

        # the active layer's annotations, sortable by any column
        # compact: small text, short rows, no icons, so hundreds of annotations stay scannable
        self.table = AnnoTable()
        self.anno_model = AnnoModel(self)
        self.anno_model.cols = saved_columns()
        self.table.setModel(self.anno_model)
        widgets.data_table(self.table)
        self.table.verticalHeader().setVisible(False)
        self.table.setWordWrap(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.setFocusPolicy(Qt.StrongFocus)
        self.table.setMouseTracking(True)
        self.table.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.table.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.table.verticalHeader().setSectionResizeMode(QHeaderView.Fixed)
        self.table.verticalHeader().setDefaultSectionSize(22)
        hh = self.table.horizontalHeader()
        hh.setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        hh.setFixedHeight(24)
        self._number_delegate = AreaDelegate(self.table)
        self.table.setAlternatingRowColors(True)     # two grays, row by row
        hh.setContextMenuPolicy(Qt.CustomContextMenu)
        hh.customContextMenuRequested.connect(lambda pos: self._columns_menu(hh.mapToGlobal(pos)))
        hh.setSectionsClickable(True)
        hh.setSortIndicatorShown(True)
        hh.setSortIndicator(0, Qt.AscendingOrder)
        hh.sortIndicatorChanged.connect(lambda col, order: self.anno_model.sort(col, order))
        self._style_columns()
        self.table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._anno_menu)
        self.table.selectionModel().selectionChanged.connect(self._selection_changed)
        self.table.doubleClicked.connect(lambda ix: self._zoom_to(ix.data(AnnoModel.ANNO)))
        QShortcut(QKeySequence.Delete, self.table, activated=self.delete_selected_annotations,
                  context=Qt.WidgetShortcut)
        self.empty = label("", "faint", wrap=True)
        self.empty.setAlignment(Qt.AlignCenter)
        self.empty.setContentsMargins(14, 18, 14, 18)
        tw = QVBoxLayout()
        tw.setContentsMargins(14, 0, 14, 6)
        tw.addWidget(self.table, 1)        # the table takes all the room the section has
        tw.addWidget(self.empty)
        tw.addStretch(0)
        tv.addLayout(tw, 1)
        split.addWidget(top)

        # ---- cells
        bottom = QWidget()
        bv = QVBoxLayout(bottom)
        bv.setContentsMargins(0, 0, 0, 0)
        bv.setSpacing(0)
        self.cell_count = label("0", "badge")
        head = _panel_header("CELLS", self.cell_count, "plus", "New class")
        head.button.clicked.connect(self.add_class)
        self.cells_head = head
        head.button.hide()
        bv.addWidget(head)
        bv.addSpacing(6)
        controls = QVBoxLayout()
        controls.setContentsMargins(14, 4, 14, 8)          # as the annotations' controls
        controls.setSpacing(8)
        self.add_class_btn = widgets.button("Add class", icon="plus")
        self.add_class_btn.setToolTip("Add class\nA new cell class")
        self.add_class_btn.clicked.connect(self.add_class)
        controls.addLayout(widgets.row(self.add_class_btn, None, spacing=6))
        self.paint_target = widgets.OneLine("dim")
        controls.addWidget(self.paint_target)
        bv.addLayout(controls)
        self.cells = widgets.data_table(_list_tree(4))   # class | cells | share | eye
        self.cells.setRootIsDecorated(False)
        self.cells.setIndentation(0)
        self.cells.setAccessibleName("Cell classes")
        self.cells.setToolTip("Cell classes\nThe selected one: new dots and brush strokes")
        self.cells.setSelectionMode(QAbstractItemView.ExtendedSelection)
        QShortcut(QKeySequence.SelectAll, self.cells, activated=self.select_all_classes, context=Qt.WidgetShortcut)
        QShortcut(QKeySequence.Delete, self.cells, activated=lambda: self.delete_classes(self.selected_classes()),
                  context=Qt.WidgetShortcut)
        for col in (2, 3):
            self.cells.header().setSectionResizeMode(col, QHeaderView.ResizeToContents)
        self.cells.setEditTriggers(QTreeWidget.EditKeyPressed | QTreeWidget.DoubleClicked)
        self.cells.customContextMenuRequested.connect(self._cell_menu)
        self.cells.itemChanged.connect(self._class_renamed)
        self.cells.itemSelectionChanged.connect(self._show_paint_target)
        self.cells.viewport().installEventFilter(self)
        self._cells_timer = QTimer(self, singleShot=True, interval=120, timeout=self._refresh_cells)
        cw = QVBoxLayout()
        cw.setContentsMargins(14, 0, 14, 6)
        cw.addWidget(self.cells, 1)
        cw.addStretch(0)
        bv.addLayout(cw, 1)
        split.addWidget(bottom)
        split.setSizes([480, 260])
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 0)

        self.set_document(annotations.AnnotationDoc(), slide_open=False)
        self._rebuild_cells()

    # ================================================================ document
    @property
    def layers(self):
        return self.doc.layers

    @property
    def active(self):
        return self.doc.active

    @active.setter
    def active(self, i):
        self.doc.active = i

    def set_document(self, doc, slide_open=True):
        """Show another slide's annotations (`slide_open` False: no slide is open, and the tab says so)."""
        if self.doc is not None and self._doc_changed in self.doc.listeners:
            self.doc.listeners.remove(self._doc_changed)
        self.doc = doc
        self.slide_open = slide_open
        doc.listeners.append(self._doc_changed)
        self._rebuild_layers()
        self._rebuild_cells()

    def _doc_changed(self):
        self._rebuild_layers()

    def _edited(self, layer=None, rebuild=True):
        """After changing the document here: tell everyone (viewer, autosave, this table)."""
        self.doc.changed(layer, rebuild)

    def _area_text(self, px2):
        mm2 = self.doc.mm2(px2)
        if mm2 is None:
            return f"{px2:,.0f}", px2                       # pixel size unknown: px²
        um2 = mm2 * 1e6                                     # µm²: one decimal (two below 1 µm²)
        return (f"{um2:,.1f}" if um2 >= 1 else f"{um2:.2f}"), um2

    # ---- the table's columns
    COLUMN_PX = 92                      # a number column's width once there are more than two (then the table scrolls sideways)

    def _style_columns(self):
        """Column widths, the number delegate and the sort arrow, after the columns changed: with the first two
        (area, perimeter) they share the width as before; with more, each keeps its width and the table scrolls."""
        hh = self.table.horizontalHeader()
        n = self.anno_model.columnCount()
        hh.setSectionResizeMode(0, QHeaderView.Fixed)
        hh.resizeSection(0, 52)
        for c in range(1, n):
            self.table.setItemDelegateForColumn(c, self._number_delegate)
            if n <= 3:
                hh.setSectionResizeMode(c, QHeaderView.Stretch)
            else:
                hh.setSectionResizeMode(c, QHeaderView.Interactive)
                hh.resizeSection(c, self.COLUMN_PX)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded if n > 3 else Qt.ScrollBarAlwaysOff)
        hh.blockSignals(True)
        hh.setSortIndicator(self.anno_model.sort_col, self.anno_model.sort_order)
        hh.blockSignals(False)

    def set_columns(self, keys):
        """Show these numbers in the table (shapestats keys), and keep the choice for next time."""
        self.anno_model.set_columns(keys)
        dialogs.settings().setValue(COLUMNS_KEY, ",".join(self.anno_model.cols) or "-")
        self._style_columns()
        self.selectionChanged.emit([])

    def _columns_menu(self, global_pos):
        self._build_columns_menu().exec(global_pos)

    def _build_columns_menu(self):
        """Tick the numbers the table should show (click a tick again to take it away); Reset: area and perimeter."""
        menu = QMenu(self)
        shown = set(self.anno_model.cols)
        for st in shapestats.STATS:
            act = menu.addAction(st.name)
            act.setCheckable(True)
            act.setChecked(st.key in shown)
            act.setToolTip(st.tip)
            act.toggled.connect(lambda on, k=st.key: self.set_columns(
                [x for x in self.anno_model.cols if x != k] + ([k] if on else [])))
        menu.addSeparator()
        menu.addAction("Reset to area and perimeter", lambda: self.set_columns(shapestats.DEFAULT))
        return menu

    # ================================================================ annotation layers
    def _rebuild_layers(self):
        """Fill the dropdown with every layer and the table with the active layer's annotations."""
        self.layer_combo.blockSignals(True)
        self.layer_combo.clear()
        for layer in self.layers:
            self.layer_combo.addItem(swatch_icon(layer.color), layer.name)
        self.layer_combo.setCurrentIndex(self.active if self.layers else -1)
        self.layer_combo.blockSignals(False)
        self.more_btn.setEnabled(bool(self.layers))
        self.layer_row.setVisible(self.slide_open and bool(self.layers))
        self.anno_head.button.setEnabled(self.slide_open)

        layer = self.layers[self.active] if self.layers else None
        annos = layer.annos if layer else []
        hh = self.table.horizontalHeader()
        self.anno_model.sort_col, self.anno_model.sort_order = hh.sortIndicatorSection(), hh.sortIndicatorOrder()
        sm = self.table.selectionModel()
        sm.blockSignals(True)
        self.anno_model.refresh(layer)       # only the rows on screen are drawn; the selection is cleared
        sm.blockSignals(False)
        self.table.setVisible(bool(annos))
        self.empty.setText("Open a slide to see and draw its annotations." if not self.slide_open else
                           "No layers. Draw, or press +"
                           if layer is None else "No annotations in this layer yet.\nDraw on the slide to add some.")
        self.empty.setVisible(not annos)

        self.anno_count.setText(str(sum(len(entry.annos) for entry in self.layers)))
        self.layer_target.setText(f"{len(annos):,} in this layer", layer.name if layer else "")
        self.layer_target.setVisible(layer is not None)
        self.columns_btn.setVisible(layer is not None and self.slide_open)
        if layer is not None and annos:
            net, _ = self._area_text(layer.area())
            unit = "µm²" if self.doc.mpp else "px²"
            self.anno_count.setToolTip(f"{layer.name}: {len(annos):,} annotation{'s' if len(annos) != 1 else ''}"
                                       f"\nMerged area {net} {unit}")
        else:
            self.anno_count.setToolTip("")
        self.selectionChanged.emit([])

    def set_active(self, index):
        if 0 <= index < len(self.layers):
            self.active = index
            self._edited(rebuild=False)

    def add_layer(self):
        self.doc.record("add layer", [])
        self.layers.append(self.doc.new_layer())
        self.active = len(self.layers) - 1
        self._edited(rebuild=False)
        self.rename_layer()

    # renaming happens right in the dropdown
    def rename_layer(self):
        if not self.layers:
            return
        c = self.layer_combo
        c.setEditable(True)
        le = c.lineEdit()
        le.setText(self.layers[self.active].name)
        le.selectAll()
        le.setFocus()
        le.editingFinished.connect(lambda: QTimer.singleShot(0, self._finish_rename))

    def _finish_rename(self):
        c = self.layer_combo
        if not c.isEditable():
            return
        name = c.lineEdit().text().strip()
        c.setEditable(False)
        layer = self.layers[self.active]
        if name and name != layer.name:
            self.doc.record("rename layer", [layer])
            layer.name = name
        self._edited(rebuild=False)

    def recolour_layer(self):
        layer = self.layers[self.active]
        col = widgets._pick_colour(self, layer.color, f"Color for {layer.name}")
        if col and col != layer.color:
            self.doc.record("change layer color", [layer])
            layer.color = col
            self._edited(layer, rebuild=False)

    def delete_layer(self):
        self.doc.record("delete layer", [])
        layer = self.layers.pop(self.active)
        self.active = max(0, min(self.active, len(self.layers) - 1))
        self._edited(rebuild=False)
        self.message.emit(f"Deleted layer '{layer.name}'")

    def layer_menu_entries(self):
        if not self.layers:
            return [("New layer", self.add_layer), ("Import annotations…", self.import_geojson)]
        layer = self.layers[self.active]

        def toggle_shown():
            layer.shown = not layer.shown
            self._edited(layer, rebuild=False)

        return [("Rename layer", self.rename_layer),
                ("Change color…", self.recolour_layer),
                ("Hide layer" if layer.shown else "Show layer", toggle_shown),
                None,
                ("New layer", self.add_layer),
                ("Import annotations…", self.import_geojson),
                ("Export layer…", lambda: self.export_geojson(layer)),
                ("Export all layers…", lambda: self.export_geojson(None)),
                ("Copy layer to aligned slides", lambda: self.copyAligned.emit([(layer, a) for a in layer.annos]),
                 bool(layer.annos) and self.aligned()),
                None,
                (f"Delete layer ({len(layer.annos)} annotation{'s' if len(layer.annos) != 1 else ''})", self.delete_layer),
                ("Delete all layers…", self.delete_all_layers)]

    def delete_all_layers(self, ask=True):
        """Every layer of the slide, with its annotations, after asking; one undo step."""
        if not self.layers:
            return
        n = sum(len(l.annos) for l in self.layers)
        if ask and not chrome.ask(
                self, "Delete all layers",
                f"Delete all {len(self.layers)} layers of this slide, with their {n:,} annotation"
                f"{'s' if n != 1 else ''}?\n\nCtrl+Z undoes it.", "Delete"):
            return
        k = len(self.layers)
        self.doc.record("delete all layers", [])
        self.doc.layers = []
        self.active = 0
        self._edited(rebuild=False)
        self.message.emit(f"Deleted {k} layers and {n:,} annotations (Ctrl+Z to undo)")

    def import_geojson(self, path=None):
        """Add the annotations in a GeoJSON file (DIVA's or QuPath's) to the open slide: into the layers of the same
        names, new layers for the rest, one undo step. Shapes the slide already has are not added twice. Cells and
        points become cell dots."""
        import json
        if not self.slide_open or self.doc is None:
            self.message.emit("Open a slide first")
            return
        if path is None:
            from . import dialogs
            path = dialogs.open_file(self, "Import annotations", "annotations",
                                     "GeoJSON (*.geojson *.json);;All files (*)")
            if not path:
                return
        name = Path(path).name
        try:
            spots = []
            found, skipped = annotations.read_geojson(json.loads(Path(path).read_text(encoding="utf-8-sig")),
                                                      self.doc.origin, self.doc.mpp, spots)
        except (OSError, ValueError) as e:
            self.message.emit(f"Can't import {name}: {e}")
            return
        if not found and not spots:
            self.message.emit(f"{name} has no areas or cells to import")
            return
        by_name = {}
        for l in self.layers:
            by_name.setdefault(l.name.casefold(), l)
        touched = [by_name[l.name.casefold()] for l in found if l.name.casefold() in by_name]
        if found:
            self.doc.record("import annotations", touched)
        added = already = 0
        for l in found:
            target = by_name.get(l.name.casefold())
            if target is None:
                self.layers.append(l)
                by_name[l.name.casefold()] = l
                added += len(l.annos)
                continue
            have = set(annotations.same_shape_keys([a.geom for a in target.annos]))
            for a, key in zip(l.annos, annotations.same_shape_keys([a.geom for a in l.annos])):
                if key in have:
                    already += 1
                else:
                    target.append(a)
                    have.add(key)
                    added += 1
        if found:
            self.active = self.layers.index(by_name[found[0].name.casefold()])
            self._edited(rebuild=False)
        cells = {"added": 0, "outside": 0, "error": ""}
        if spots:
            self.cellsImported.emit(spots, bool(found), cells)
            already += len(spots) - cells["added"] - cells["outside"] if not cells["error"] else 0
        what = [f"{n:,} {w}{'s' if n != 1 else ''}" for n, w in ((added, "annotation"), (cells["added"], "cell")) if n]
        extra = (f", {already:,} already here" if already else "") + (f", {skipped:,} left out (not areas)" if skipped else "")
        extra += f", {cells['outside']:,} cells outside the slide left out" if cells["outside"] else ""
        extra += f". Cells not imported: {cells['error']}" if cells["error"] else ""
        self.message.emit(f"Imported {' and '.join(what) or '0 annotations'}{extra}. Ctrl+Z undoes it")

    def export_geojson(self, layer=None, path=None):
        """Save one layer (or all) as GeoJSON, to take annotations out of DIVA (QuPath can import it)."""
        if path is None:
            stem = Path(self.doc.slide_name or "annotations").stem
            name = f"{stem} - {layer.name}.geojson" if layer is not None else f"{stem}.geojson"
            from . import dialogs
            path = dialogs.save_file(self, "Export annotations as GeoJSON", "annotations", name,
                                     "GeoJSON (*.geojson *.json)")
            if not path:
                return None
        layers = [layer] if layer is not None else None
        try:
            self.doc.export_geojson(path, layers)
        except OSError as e:
            self.message.emit(f"Couldn't export: {e}")
            return None
        n = sum(len(l.annos) for l in (layers or self.layers))
        self.message.emit(f"Exported {n} annotation{'s' if n != 1 else ''} to {Path(path).name}")
        from . import exports
        exports.record("GeoJSON", f"layer {layer.name}" if layer is not None else "all layers", [path],
                       [self.doc.slide_name] if self.doc.slide_name else [])
        return path

    def _layer_menu(self, global_pos):
        widgets._menu(self, self.layer_menu_entries(), self.message.emit).exec(global_pos)

    # ---- annotations of the active layer
    def _selected_annos(self):
        """Indexes (into the active layer) of the selected table rows."""
        return np.flatnonzero(self.anno_model.selected).tolist()

    def selected_annotations(self):
        """The selected rows' Annotation objects (of the active layer)."""
        if not self.layers:
            return []
        layer = self.layers[self.active]
        return [layer.annos[ai] for ai in self._selected_annos() if 0 <= ai < len(layer.annos)]

    def select_annotations(self, annos, layer=None, mode="replace"):
        """Select shapes in the table (the viewer's Select tool). `layer`: their layer's index; picking
        a shape of another layer makes that layer the active one first. `mode`: "replace", "add",
        "toggle" (Shift / Ctrl-click) or "remove" (Ctrl + lasso). Scrolls the first one into view."""
        if layer is not None and layer != self.active and 0 <= layer < len(self.layers):
            self.set_active(layer)                       # rebuilds the table, selection cleared
            mode = "replace"
        lay = self.layers[self.active] if self.layers else None
        if lay is None:
            return
        want = {id(a) for a in annos}
        m = self.anno_model
        ais = [ai for ai, a in enumerate(lay.annos) if id(a) in want]
        rows = sorted(int(m.row_of[ai]) for ai in ais if ai < len(m.row_of))
        sm = self.table.selectionModel()
        sel = QItemSelection()                   # neighboring rows as one range: one call for any number
        start = prev = None
        for r in rows + [None]:
            if r is not None and prev is not None and r == prev + 1:
                prev = r
                continue
            if start is not None:
                sel.select(m.index(start, 0), m.index(prev, m.columnCount() - 1))
            start = prev = r
        flag = (QItemSelectionModel.Toggle if mode == "toggle" else
                QItemSelectionModel.Deselect if mode == "remove" else QItemSelectionModel.Select)
        sm.blockSignals(True)                    # one update of our record below, not one per piece
        if mode == "replace":
            sm.clearSelection()
            m.selected[:] = False
        if rows:
            sm.select(sel, flag | QItemSelectionModel.Rows)
            idx = np.array(ais, np.int64)
            m.selected[idx] = (~m.selected[idx] if mode == "toggle" else mode != "remove")
        sm.blockSignals(False)
        self.table.viewport().update()
        if rows:
            self.table.scrollTo(m.index(rows[0], 0))
        self._emit_selection()

    def clear_annotation_selection(self):
        if self.table.selectionModel().hasSelection():
            self.table.clearSelection()

    def delete_selected_annotations(self):
        sel = self._selected_annos()
        if not sel:
            return
        layer = self.layers[self.active]
        self.doc.record(f"delete {len(sel)} annotation{'s' if len(sel) > 1 else ''}", [layer])
        for ai in reversed(sel):
            del layer.annos[ai]
        self._edited(layer)
        self.message.emit(f"Deleted {len(sel)} annotation{'s' if len(sel) > 1 else ''} (Ctrl+Z to undo)")

    def move_selected(self, to):
        sel = self._selected_annos()
        if not sel:
            return
        self.doc.record(f"move to {self.layers[to].name}", [self.layers[self.active], self.layers[to]])
        src = self.layers[self.active].annos
        moved = [src[ai] for ai in sel]
        for ai in reversed(sel):
            del src[ai]
        self.layers[to].annos.extend(moved)
        self.layers[self.active].changed()
        self._edited(self.layers[to])
        self.message.emit(f"Moved {len(moved)} annotation{'s' if len(moved) > 1 else ''} to {self.layers[to].name}")

    def merge_entry(self):
        """The menu entry that merges the selected annotations into one (needs two or more)."""
        sel = self.selected_annotations()
        label = f"Merge {len(sel)} into one annotation" if len(sel) > 1 else "Merge into one annotation"
        return (label, self.merge_selected, len(sel) > 1)

    def merge_selected(self):
        """Merge the selected annotations (of the active layer) into one: their union, keeping the first one's
        row and kind (a mix of kinds becomes a polygon); one undo step. Shapes that don't touch become
        one annotation in several pieces. Returns the merged Annotation, or None."""
        sel = self._selected_annos()
        if len(sel) < 2:
            return None
        layer = self.layers[self.active]
        annos = [layer.annos[ai] for ai in sel]
        g = annotations.polygonal(annotations.shapely.union_all([a.geom for a in annos]))
        if not g.is_valid:
            g = annotations.polygonal(annotations.shapely.make_valid(g))
        if g.is_empty:
            return None
        kinds = {a.kind for a in annos}
        kind = kinds.pop() if len(kinds) == 1 else "polygon"
        self.doc.record(f"merge {len(sel)} annotations", [layer])
        merged = annotations.Annotation(g, kind, annos[0].id)
        for ai in reversed(sel[1:]):
            del layer.annos[ai]
        layer.annos[sel[0]] = merged
        self._edited(layer)
        self.select_annotations([merged], self.active)
        parts = len(getattr(g, "geoms", [g]))
        self.message.emit(f"Merged {len(sel)} shapes")
        return merged

    def anno_menu_entries(self):
        sel = self._selected_annos()
        if not sel:
            return self.layer_menu_entries()
        one = len(sel) == 1
        targets = [(l.name, (lambda k=k: self.move_selected(k))) for k, l in enumerate(self.layers) if k != self.active]
        return [("Zoom to annotation", lambda: self._zoom_to(sel[0]), one),
                None,
                ("Move to layer", targets, bool(targets)),
                self.merge_entry(),
                None,
                ("Delete" if one else f"Delete {len(sel)} annotations", self.delete_selected_annotations)]

    def _selection_changed(self, selected, deselected):
        self.anno_model.note_selection(selected, deselected)
        self._emit_selection()

    def _emit_selection(self):
        layer = self.layers[self.active] if self.layers else None
        if layer is None:
            return
        self.selectionChanged.emit([layer.annos[ai].geom for ai in self._selected_annos()])

    def _zoom_to(self, ai):
        layer = self.layers[self.active]
        if 0 <= ai < len(layer.annos):
            self.zoomRequested.emit(layer.annos[ai].geom)

    def _anno_menu(self, pos):
        row = self.table.rowAt(pos.y())
        if row >= 0 and not self.table.selectionModel().isRowSelected(row, QModelIndex()):
            self.table.clearSelection()
            self.table.selectRow(row)
        widgets._menu(self.table, self.anno_menu_entries(), self.message.emit).exec(self.table.viewport().mapToGlobal(pos))

    # ================================================================ cell classes
    # The open slide's cells (a cells.CellSet): one row per class with its color, how many cells it has
    # and their share, and an eye to hide or show the class. Rename (double-click or F2), recolor, add a
    # class, select its cells on the slide, delete its cells, or delete the class with them; everything
    # but hiding is undoable (Ctrl+Z), in the slide's one history.
    def set_cells(self, cells):
        """Show another slide's cells (None: it has none)."""
        old = self.cell_set
        if old is not None and self._cells_changed in old.listeners:
            old.listeners.remove(self._cells_changed)
        self.cell_set = cells
        if old is not cells:
            self.cells.clearSelection()
        if cells is not None:
            cells.listeners.append(self._cells_changed)
        self._rebuild_cells()

    def _cells_changed(self, cells, idx):
        if cells is self.cell_set:
            self._cells_timer.start()                 # counts change with every edit: refresh once they settle

    def _refresh_cells(self):
        if self.cells.state() == QAbstractItemView.EditingState:
            self._cells_timer.start()                 # not while a name is being typed
            return
        self._rebuild_cells()

    def current_class(self):
        """The selected assignment for new dots, or None when Unassigned is selected."""
        item = self.cells.currentItem()
        k = self._class_of(item) if item is not None and item.isSelected() else None
        cs = self.cell_set
        return k if cs is not None and k in cs.live_classes() else None

    def set_current_class(self, k):
        k = UNASSIGNED if k is None else k
        for q in range(self.cells.topLevelItemCount()):
            item = self.cells.topLevelItem(q)
            if self._class_of(item) == k:
                self.cells.setCurrentItem(item)
                return

    def _rebuild_cells(self, edit=None):
        cs = self.cell_set
        keep = self.current_class()
        picked = set(self.selected_classes())
        self.cells.blockSignals(True)
        self.cells.clear()
        edit_item = None
        live = cs.live_classes() if cs is not None else []
        counts = cs.class_counts(self.cell_threshold, by_class=False, include_unassigned=True) if cs is not None else None
        counted = cs.counted() if cs is not None else None                      # (not hidden runs)
        total = int(counts[UNASSIGNED] + sum(counts[k] for k in live if counted[k])) if counts is not None else 0
        loose = cs is not None and len(cs.rows_of_class(UNASSIGNED)) > 0     # dots detection left with no class
        for k in ((UNASSIGNED,) if loose else ()) + tuple(live) if self.slide_open else ():
            unassigned = k == UNASSIGNED
            name, color, shown = [UNASSIGNED_NAME, UNASSIGNED_COLOR, True] if unassigned else cs.classes[k][:3]
            n = int(counts[k]) if counts is not None else 0
            pct = 100 * n / total if total and counted[k] else 0.0
            it = QTreeWidgetItem(self.cells, [name, f"{n:,}", f"{pct:.0f}%" if n and counted[k] else "", ""])
            it.setIcon(0, dot_icon(color if shown else theme.TEXT_FAINT, 12))
            it.setData(0, Qt.UserRole, k)
            if not unassigned:
                it.setFlags(it.flags() | Qt.ItemIsEditable)
                it.setIcon(3, icons.icon("eye" if shown else "eye_off", 14, theme.TEXT_DIM if shown else theme.TEXT_FAINT))
                it.setToolTip(3, "Hide this class" if shown else "Show this class")
            dim = QColor(theme.TEXT_FAINT if not shown else theme.TEXT_DIM)
            for col in (1, 2):
                it.setForeground(col, dim)
                it.setTextAlignment(col, Qt.AlignRight | Qt.AlignVCenter)
            if not shown:
                it.setForeground(0, QColor(theme.TEXT_FAINT))
            it.setToolTip(0, ("Unassigned\nDetected nuclei without a class" if unassigned else
                              f"{name}: {n:,} cells ({pct:.1f}% of the slide's cells)" + ("" if shown else ", hidden")))
            if edit == k:
                edit_item = it
        self.cells.blockSignals(False)
        self.cells.setVisible(self.slide_open)
        self.cells_head.button.setEnabled(self.slide_open)
        self.add_class_btn.setEnabled(self.slide_open)
        self.cell_count.setText(f"{total:,}")
        self.cell_count.setToolTip(f"{total:,} cells on this slide" if self.slide_open else "")
        if edit_item is not None:
            self.cells.setCurrentItem(edit_item)
            self.cells.editItem(edit_item, 0)
        else:
            self.set_current_class(keep)
            if len(picked) > 1:                 # several were selected: they stay so
                for q in range(self.cells.topLevelItemCount()):
                    item = self.cells.topLevelItem(q)
                    item.setSelected(self._class_of(item) in picked)
        self._show_paint_target()

    def selected_classes(self):
        """The class numbers of the selected rows (UNASSIGNED among them), in list order."""
        rows = (self.cells.topLevelItem(q) for q in range(self.cells.topLevelItemCount()))
        return [self._class_of(it) for it in rows if it.isSelected()]

    def select_all_classes(self):
        """Ctrl+A in the list: every row, and with them every cell on the slide."""
        self.cells.selectAll()
        self.cellsSelectAll.emit()

    def unassigned_picked(self):
        """Whether the Unassigned row is the one new dots go to."""
        item = self.cells.currentItem()
        return item is not None and item.isSelected() and self._class_of(item) == UNASSIGNED

    def _show_paint_target(self):
        k = self.current_class()
        text = (f"Brush and new dots: {self.cell_set.classes[k][0]}" if k is not None else
                "New dots: no class" if self.unassigned_picked() else "Pick a class to place or paint dots")
        self.paint_target.setText(text)
        self.paint_target.setVisible(self.slide_open)

    def _class_of(self, item):
        return item.data(0, Qt.UserRole) if item is not None else None

    def _push(self, label, step):
        if step is not None and self.doc is not None:
            self.doc.push_step(label, step)

    def add_class(self):
        """+ on the CELLS header: a new, empty class (a new bucket for cells), named right away."""
        cs = self.cell_set
        if cs is None and self.make_cell_set is not None:
            cs = self.make_cell_set()                 # a slide without cells: an empty set to hold classes
        if cs is None:
            self.message.emit("Open a slide first")
            return
        got = cs.add_class()
        if got is None:
            self.message.emit(f"A slide can have at most {len(cs.classes)} cell classes")
            return
        k, step = got
        self._push("add cell class", step)
        self._rebuild_cells(edit=k)

    def _class_renamed(self, item, column):
        if column != 0 or self.cell_set is None:
            return
        k, name = self._class_of(item), item.text(0).strip()
        cs = self.cell_set
        if k == UNASSIGNED:
            return
        if name.casefold() == UNASSIGNED_NAME.casefold():
            self.message.emit(f"“{UNASSIGNED_NAME}” is reserved for dots without a class")
        elif name and name != cs.classes[k][0]:
            self._push("rename cell class", cs.change_classes(lambda cl: cl[k].__setitem__(0, name)))
        QTimer.singleShot(0, self._rebuild_cells)

    def recolour_class(self, k):
        cs = self.cell_set
        col = widgets._pick_colour(self, cs.classes[k][1], f"Color for {cs.classes[k][0]}")
        if col and col != cs.classes[k][1]:
            self._push("change cell class color", cs.change_classes(lambda cl: cl[k].__setitem__(1, col)))

    def toggle_class(self, k):
        cs = self.cell_set
        cs.set_class_shown(k, not cs.classes[k][2])

    def delete_class_cells(self, k):
        """Delete every cell of a class (the class stays, empty)."""
        cs = self.cell_set
        rows = cs.rows_of_class(k)
        name = cs.class_name(k)
        e = cs.edit(rows, delete=True)
        if e is not None:
            self._push(f"delete {len(rows):,} {name} cells", e)
            self.message.emit(f"Deleted {len(rows):,} {name} cells (Ctrl+Z to undo)")

    def delete_class(self, k):
        """Delete a class and its cells."""
        cs = self.cell_set
        n, name = len(cs.rows_of_class(k)), cs.classes[k][0]
        self._push(f"delete cell class {name}", cs.remove_class(k))
        self.message.emit(f"Deleted class '{name}' and its {n:,} cells (Ctrl+Z to undo)")

    def delete_classes(self, ks):
        """Delete several rows with their cells, as one step: classes, and the Unassigned dots if it is one."""
        cs = self.cell_set
        if cs is None or not ks:
            return
        real = [k for k in ks if k != UNASSIGNED]
        if ks == real and len(real) == 1:
            self.delete_class(real[0])
        elif not real:
            self.delete_class_cells(UNASSIGNED)
        else:
            n = sum(len(cs.rows_of_class(k)) for k in ks)
            what = "1 cell class" if len(real) == 1 else f"{len(real)} cell classes"
            self._push(f"delete {what}", cs.remove_classes(ks))
            self.message.emit(f"Deleted {what} and {n:,} cells (Ctrl+Z to undo)")

    def merge_classes(self, ks, into):
        """Move the cells of the classes `ks` (UNASSIGNED: the dots with none) to class `into`, and delete
        those classes, as one step."""
        cs = self.cell_set
        ks = [k for k in ks if k != into]
        if not ks:
            return
        name = cs.classes[into][0]
        n = sum(len(cs.rows_of_class(k)) for k in ks)
        self._push(f"merge cell classes into {name}", cs.merge_classes(ks, into))
        self.set_current_class(into)
        self.message.emit(f"Merged {n:,} cells into {name} (Ctrl+Z to undo)")

    def _delete_all_entry(self):
        cs = self.cell_set
        every = list(cs.live_classes())
        if len(cs.rows_of_class(UNASSIGNED)):
            every.append(UNASSIGNED)
        return ("Delete all classes and cells", lambda: self.delete_classes(every), bool(every))

    def _many_entries(self, clicked, ks):
        """The right-click menu for several selected rows: merged into the one clicked (or, from Unassigned,
        the first class among them)."""
        cs = self.cell_set
        real = [k for k in ks if k != UNASSIGNED]
        into = clicked if clicked != UNASSIGNED else real[0]
        shown = [k for k in ks if k == UNASSIGNED or cs.classes[k][2]]
        return [("Select their cells on the slide", lambda: self.cellClassSelect.emit(shown),
                 any(len(cs.rows_of_class(k)) for k in shown)),
                (f"Merge {len(ks)} into '{cs.classes[into][0]}'", lambda: self.merge_classes(ks, into)),
                None,
                ("New class", self.add_class),
                None,
                (f"Delete these {len(ks)} and their cells", lambda: self.delete_classes(ks)),
                self._delete_all_entry()]

    def _cell_entries(self, it):
        if self.cell_set is None:
            return [("New class", self.add_class)]
        if it is None:
            return [("New class", self.add_class), None, self._delete_all_entry()]
        k = self._class_of(it)
        picked = self.selected_classes()
        if len(picked) > 1 and k in picked:
            return self._many_entries(k, picked)
        n = len(self.cell_set.rows_of_class(k))
        if k == UNASSIGNED:
            return [("Select unassigned dots", lambda: self.cellClassSelect.emit(k), n > 0),
                    ("New class", self.add_class),
                    None,
                    (f"Delete its {n:,} dots", lambda: self.delete_class_cells(k), n > 0),
                    self._delete_all_entry()]
        name, _c, shown = self.cell_set.classes[k][:3]
        return [("Rename\tF2", lambda: self.cells.editItem(it, 0)),
                ("Change color…", lambda: self.recolour_class(k)),
                ("Hide" if shown else "Show", lambda: self.toggle_class(k)),
                ("Select its cells on the slide", lambda: self.cellClassSelect.emit(k), n > 0 and shown),
                None,
                ("New class", self.add_class),
                None,
                (f"Delete its {n:,} cells", lambda: self.delete_class_cells(k), n > 0),
                (f"Delete class '{name}' and its cells", lambda: self.delete_class(k)),
                self._delete_all_entry()]

    def _cell_menu(self, pos):
        it = self.cells.itemAt(pos)
        if it is not None and not it.isSelected():    # right-click inside a selection keeps it
            self.cells.setCurrentItem(it)
        widgets._menu(self.cells, self._cell_entries(it), self.message.emit).exec(self.cells.viewport().mapToGlobal(pos))

    def eventFilter(self, obj, event):
        if (obj is self.cells.viewport()
                and event.type() in (QEvent.MouseButtonPress, QEvent.MouseButtonDblClick, QEvent.MouseButtonRelease)
                and event.button() == Qt.LeftButton):
            pos = event.position().toPoint()
            if self.cells.indexAt(pos).column() == 3:
                # The visibility control must not change the active class.
                if event.type() == QEvent.MouseButtonRelease:
                    self._cell_clicked(self.cells.itemAt(pos), 3)
                return True
        return super().eventFilter(obj, event)

    def _cell_clicked(self, item, column):
        k = self._class_of(item)
        if column == 3 and self.cell_set is not None and k != UNASSIGNED:
            self.toggle_class(k)
