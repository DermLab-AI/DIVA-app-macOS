"""The Review tab: analysis runs on the open slide, their records, summaries and objects."""

import numpy as np

from PySide6.QtCore import QAbstractTableModel, QItemSelection, QItemSelectionModel, QModelIndex, QRect, Qt
from PySide6.QtGui import QColor, QKeySequence, QPainter, QShortcut
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QMenu,
                               QSizePolicy, QToolButton, QTreeWidget, QTreeWidgetItem, QWidget)

from . import icons, runs, sessionlog, shapestats, theme
from .label_tab import AnnoTable
from .widgets import OneLine, Page, Section, button, data_table, form_row, label, row, swatch_icon


class ObjectModel(QAbstractTableModel):
    """A run's objects for the Review tab's table: one row per object (an area run: number, class, area, then each
    shape number the run has, see shapestats; a nucleus run: number, class, score), sortable by any column, narrowed to
    one class or not. Columns are NumPy arrays; the table asks only for the rows on screen, so a run with 100,000
    objects lists as quickly as one with ten."""
    OBJ = Qt.UserRole + 1              # role: the row's object index in the run

    def __init__(self):
        super().__init__()
        self.objs, self.names, self.colors, self.nuclei, self.unit, self.mpp = None, [], [], False, "µm²", None
        self.stats = []                        # the shapestats keys after area (an area run's shape numbers)
        self.order = np.zeros(0, np.int64)
        self.row_of = np.zeros(0, np.int64)
        self.only = None                       # a class number: only its objects
        self.sort_col, self.sort_order = 0, Qt.AscendingOrder

    def set_run(self, objs, names, colors, nuclei, unit, mpp=None):
        self.beginResetModel()
        self.objs, self.names, self.colors, self.nuclei, self.unit = objs, list(names), list(colors), nuclei, unit
        self.mpp = mpp
        self.stats = [] if nuclei or objs is None else [
            k for k in shapestats.KEYS if k != "area" and k in objs]
        self.only = None
        self.sort_col = min(self.sort_col, 2 + len(self.stats))
        self._order()
        self.endResetModel()

    def add_stats(self):
        """The shape numbers have arrived in the objects: their columns go in among any it had (positions), the
        rows and their order as they were."""
        if self.objs is None or self.nuclei:
            return
        new = [k for k in shapestats.KEYS if k != "area" and k in self.objs]
        by = self.stats[self.sort_col - 3] if self.sort_col >= 3 else None
        for i, key in enumerate(new):
            if i >= len(self.stats) or self.stats[i] != key:
                self.beginInsertColumns(QModelIndex(), 3 + i, 3 + i)
                self.stats.insert(i, key)
                self.endInsertColumns()
        if by is not None:
            self.sort_col = 3 + self.stats.index(by)

    def set_only(self, k):
        self.beginResetModel()
        self.only = k
        self._order()
        self.endResetModel()

    def _um(self):
        return self.unit == "µm²"

    def _stat_values(self, key):
        """An object-column's numbers as the table shows them (µm, or px without a pixel size)."""
        v = np.asarray(self.objs[key], np.float64)
        return v * float(self.mpp or 1.0) if key in ("cx", "cy") else v

    def _value(self):
        n = 0 if self.objs is None else len(self.objs["cls"])
        idx = np.arange(n)
        if self.sort_col == 1:
            return self.objs["cls"].astype(np.int64)
        if self.sort_col == 2 and n:
            return self.objs["score"] if self.nuclei else self.objs["area"]
        if self.sort_col >= 3 and n and self.sort_col - 3 < len(self.stats):
            return np.nan_to_num(self._stat_values(self.stats[self.sort_col - 3]), nan=-1.0)
        return idx

    def _order(self):
        n = 0 if self.objs is None else len(self.objs["cls"])
        idx = np.arange(n)
        keep = idx if self.only is None else np.flatnonzero(self.objs["cls"] == self.only)
        key = self._value()[keep] if n else keep
        o = keep[np.lexsort((keep, key))] if len(keep) else keep
        if self.sort_order == Qt.DescendingOrder:
            o = o[::-1]
        self.order = o.astype(np.int64)
        self.row_of = np.full(n, -1, np.int64)
        self.row_of[self.order] = np.arange(len(self.order))

    def sort(self, column, order=Qt.AscendingOrder):
        self.layoutAboutToBeChanged.emit()
        old = self.persistentIndexList()
        of = [(int(self.order[i.row()]), i.column()) if i.isValid() and i.row() < len(self.order) else None for i in old]
        self.sort_col, self.sort_order = column, order
        self._order()
        self.changePersistentIndexList(old, [self.index(int(self.row_of[a]), c) if a is not None and self.row_of[a] >= 0
                                             else QModelIndex() for a, c in (x or (None, 0) for x in of)])
        self.layoutChanged.emit()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.order)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else 3 + len(self.stats)

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if orientation != Qt.Horizontal:
            return None
        if role == Qt.DisplayRole:
            if section < 3:
                return ["#", "CLASS", "SCORE" if self.nuclei else f"AREA {self.unit}"][section]
            return shapestats.head(shapestats.BY_KEY[self.stats[section - 3]], self._um())
        if role == Qt.ToolTipRole and section >= 3:
            st = shapestats.BY_KEY[self.stats[section - 3]]
            return f"{st.name}\n{st.tip}"
        return None

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid() or index.row() >= len(self.order):
            return None
        i = int(self.order[index.row()])
        col = index.column()
        if role == self.OBJ:
            return i
        k = int(self.objs["cls"][i])
        if role == Qt.DisplayRole:
            if col == 0:
                return str(i + 1)
            if col == 1:
                return self.names[k] if k < len(self.names) else str(k)
            if col >= 3:
                key = self.stats[col - 3]
                return shapestats.text(shapestats.BY_KEY[key], float(self._stat_values(key)[i]), self._um())
            return f"{float(self.objs['score'][i]):.2f}" if self.nuclei else f"{float(self.objs['area'][i]):,.1f}"
        if role == Qt.DecorationRole and col == 1 and k < len(self.colors):
            return swatch_icon(self.colors[k], 10)
        if role == Qt.ForegroundRole:
            return QColor(theme.TEXT_FAINT if col == 0 else theme.TEXT)
        if role == Qt.TextAlignmentRole and col >= 2:
            return int(Qt.AlignRight | Qt.AlignVCenter)
        return None


def _when(t):
    import time as _t
    return _t.strftime("%d %b %H:%M", _t.localtime(t)) if t else ""


def _num(v):
    return f"{v:g}" if isinstance(v, (int, float)) else "?"


def record_text(run):
    """How a run was made, as lines (the summary's tooltip)."""
    rec = run.get("record") or {}
    sl = rec.get("slide") or {}
    out = [f"Run {run['id']}, {_when(run.get('ended') or run['started'])}"]
    m = rec.get("model") or {}
    if run["kind"] == "area" and rec.get("method") == "color":
        out.append(f"Tissue found by its color, {_num(rec.get('mpp'))} µm/px")
    elif run["kind"] == "area":
        out.append(f"{m.get('type', 'Model')} '{m.get('name', run['title'])}' (model {m.get('id')}, "
                   f"version {m.get('version', '?')})")
        if m.get("trained_at"):
            out.append(f"Trained {_when(m['trained_at'])} on {m.get('trained_on', '?')} slide(s), "
                       f"{(m.get('accuracy') or 0) * 100:.1f}% on {m.get('validated_on') or 'kept-back areas'}")
        out.append(f"{_num(rec.get('mpp'))} µm/px, min. size "
                   + (f"{rec['min_area']:,.0f} µm²" if rec.get("min_area") else "off"))
    elif run["kind"] == "clusters":
        c = rec.get("clustering") or {}
        out.append(f"{c.get('name', run['title'])}: {c.get('k', '?')} clusters of {rec.get('backbone', 'the backbone')} "
                   f"embeddings at {_num(rec.get('mpp'))} µm/px" + (", stain evened out" if c.get("even_out") else ""))
    elif run["kind"] == "similar":
        out.append(f"Similar to {rec.get('example', 'an example')}, {rec.get('backbone', '')} at "
                   f"{_num(rec.get('mpp'))} µm/px")
    elif run["kind"] == "prediction":
        m = rec.get("model") or {}
        out.append(f"{'MIL model' if m.get('method') == 'mil' else 'Model'} '{m.get('name', run['title'])}' (from "
                   f"{m.get('n', '?')} slides, AUC {_num(round(m.get('auc') or 0, 2))} in cross-validation) at "
                   f"{_num(rec.get('mpp'))} µm/px")
        if m.get("method") == "mil":
            out.append(f"Colored: tissue scoring above all but {_num((m.get('false_rate') or 0.01) * 100)}% of the "
                       "other values' tissue")
    elif run["kind"] == "phenotype":
        m = rec.get("model") or {}
        source = rec.get("source_nuclei_run")
        st = rec.get("stain")
        if st:
            where = {"nucleus": f"the nucleus ({_num(st.get('nucleus_um'))} µm circle)",
                     "ring": f"the ring out to {_num(st.get('ring_um'))} µm",
                     "cell": f"the whole cell ({_num(st.get('ring_um'))} µm)"}.get(st.get("compartment"), "?")
            out.append(f"Stain positivity '{m.get('name', run['title'])}' at {_num(rec.get('mpp'))} µm/px")
            out.append(f"Positive: mean DAB optical density in {where} {_num(st.get('cutoff'))} or more")
        else:
            out.append(f"Phenotyper '{m.get('name', run['title'])}', {m.get('version', '')}, "
                       f"{_num(rec.get('mpp'))} µm/px")
            if rec.get("cutoff"):
                out.append(f"'{rec['cutoff']['class']}' from {rec['cutoff']['at']}% probability")
        out.append(f"Nucleus centers from run {source}" if source is not None
                   else f"Nuclei detected during this run ({rec.get('detector', 'InstanSeg')})")
    elif run["kind"] == "nuclei":
        d = rec.get("detector") or {}
        out.append(f"{d.get('long') or d.get('name', run['title'])} at {d.get('mpp', '?')} µm/px ({d.get('licence', '')})")
        if d.get("trained"):
            t = d["trained"]
            out.append(f"Trained as '{t.get('name', '')}', {t.get('version', '')}, on {t.get('dots') or 0:,} dots")
        if d.get("min_dist"):
            out.append(f"At least {d['min_dist']:g} µm apart")
    else:
        out.append(f"{rec.get('backbone', 'Backbone')} at {_num(rec.get('mpp'))} µm/px, "
                   f"{(rec.get('profile') or {}).get('name') or 'new colors'}"
                   + (", stain evened out" if rec.get("even_out") else ""))
    if rec.get("region") is not None:
        x, y, w, h = rec["region"]
        what = f"Layer '{rec['layer']}', within" if rec.get("layer") else "Field of view:"
        out.append(f"{what} {w:,} × {h:,} px at ({x:,}, {y:,})")
    out.append(f"{sl.get('name', '')}, {sl.get('width', 0):,} × {sl.get('height', 0):,} px, "
               f"{sl.get('mpp') or 'no'} µm/px")
    if rec.get("secs") is not None:
        out.append(f"{rec['secs']:.1f} s on the {rec.get('device', '?')}, DIVA {rec.get('diva') or rec.get('demn', '?')}")
    return "\n".join(out)


class SummaryGrid(QWidget):
    """The Review tab's summary: a row per class (its color, its name taking the room that is left, shortened
    with "…" when it must be, then its numbers), under small column titles. The number columns are as wide as their
    title or their widest number, so nothing is cut off. Drawn like every other table (widgets.data_table): a
    header band, rows in two grays, hairlines between rows and columns."""

    def __init__(self):
        super().__init__()
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(1, 1, 1, 1)
        self.grid.setHorizontalSpacing(0)
        self.grid.setVerticalSpacing(0)
        self.rows = []                   # [(name label, [value labels])] (tests)

    @staticmethod
    def _cell(lb, left=6):
        lb.setContentsMargins(left, 2, 6, 2)
        return lb

    def paintEvent(self, e):
        if not self.rows:
            return
        g = self.grid
        p = QPainter(self)
        w = self.width()
        n_rows, n_cols = len(self.rows) + 1, g.columnCount()
        for r in range(n_rows):
            c = g.cellRect(r, 1)
            p.fillRect(QRect(0, c.top(), w, c.height()),
                       QColor(theme.TABLE_HEAD if r == 0 else theme.ROW if r % 2 else theme.ROW_ALT))
        p.setPen(QColor(theme.GRID))
        for r in range(n_rows):                           # under each row
            y = g.cellRect(r, 1).bottom()
            p.drawLine(0, y, w, y)
        bottom = g.cellRect(n_rows - 1, 1).bottom()
        for col in range(2, n_cols):                      # between columns (the swatch and name are one)
            x = g.cellRect(0, col).left()
            p.drawLine(x, 0, x, bottom)
        p.drawRect(0, 0, w - 1, bottom + 1)
        p.end()

    def set_rows(self, heads, rows):
        while self.grid.count():
            w = self.grid.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        self.rows = []
        for c in range(self.grid.columnCount()):
            self.grid.setColumnStretch(c, 0)
        if not rows:
            self.hide()
            return
        self.show()
        self.grid.addWidget(self._cell(label("CLASS", "tableHead")), 0, 0, 1, 2)
        for j, h in enumerate(heads):
            hd = self._cell(label(" ".join(w if "²" in w else w.upper() for w in h.split()), "tableHead"))
            hd.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            hd.ensurePolished()                  # its small header font, not the default one, sets the width
            hd.setMinimumWidth(hd.fontMetrics().horizontalAdvance(hd.text()) + 14)
            self.grid.addWidget(hd, 0, 2 + j)
        for i, (color, name, vals) in enumerate(rows, start=1):
            sw = self._cell(QLabel(), 6)
            sw.setPixmap(swatch_icon(color, 10).pixmap(10, 10))
            self.grid.addWidget(sw, i, 0)
            nm = self._cell(OneLine(), 0)
            nm.setText(name)
            self.grid.addWidget(nm, i, 1)
            vl = []
            for j, v in enumerate(vals):
                lb = self._cell(label(v))
                lb.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.grid.addWidget(lb, i, 2 + j)
                vl.append(lb)
            self.rows.append((nm, vl))
        self.grid.setColumnStretch(1, 1)
        self.update()


class ReviewTab(Page):
    """Review: the open slide's analysis runs (each with its analysis ID), the one shown on the slide, what it
    found and its objects. Everything it does goes through `host` (review_host.ReviewHost)."""

    def __init__(self):
        super().__init__()
        self.host = None
        self.run = None
        self._runs = []
        self._quiet = False

        self.runs_badge = label("", "badge")
        self.delete_btn = QToolButton()                  # the visible way to delete (also Del, and right-click)
        self.delete_btn.setObjectName("iconButton")
        self.delete_btn.setIcon(icons.icon("trash", 16))
        self.delete_btn.setToolTip("Delete run\nThe selected result (Del). Ctrl+Z undoes")
        self.delete_btn.clicked.connect(self._delete_current)
        head = QWidget()
        hl = QHBoxLayout(head)
        hl.setContentsMargins(0, 0, 0, 0)
        hl.setSpacing(6)
        hl.addWidget(self.runs_badge)
        hl.addWidget(self.delete_btn)
        s = self.add(Section("Runs", head))
        self.empty = label("No analysis results", "faint")
        s.add(self.empty)
        self.run_list = QTreeWidget()
        data_table(self.run_list)
        self.run_list.setHeaderLabels(["#", "RUN", "WHEN"])
        self.run_list.setRootIsDecorated(False)
        self.run_list.setIndentation(0)
        self.run_list.setFixedHeight(150)
        self.run_list.setAlternatingRowColors(True)
        self.run_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        hd = self.run_list.header()
        hd.setStretchLastSection(False)
        hd.setSectionResizeMode(0, QHeaderView.Fixed)
        hd.setSectionResizeMode(1, QHeaderView.Stretch)
        hd.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        hd.resizeSection(0, 40)
        self.run_list.currentItemChanged.connect(self._run_picked)
        self.run_list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.run_list.customContextMenuRequested.connect(self._run_menu)
        sc = QShortcut(QKeySequence(QKeySequence.Delete), self.run_list)
        sc.setContext(Qt.WidgetShortcut)
        sc.activated.connect(self._delete_current)
        s.add(self.run_list)
        self.runs_section = s

        s = self.add(Section("Summary"))
        self.made_with = OneLine("dim")
        s.add(self.made_with)
        self.scope = label("", "dim", wrap=True)
        s.add(self.scope)
        self.total = OneLine("faint")
        s.add(self.total)
        self.summary = SummaryGrid()
        s.add(self.summary)
        self.summary_section = s

        s = self.add(Section("Objects"))
        self.only = QComboBox()
        self.only.currentIndexChanged.connect(self._only_changed)
        s.add(form_row("Show", self.only))
        self.locate_btn = button("Center selected object")
        self.locate_btn.setEnabled(False)
        self.locate_btn.clicked.connect(self._locate_object)
        s.add(self.locate_btn)
        self.table = AnnoTable()
        self.objects = ObjectModel()
        self.table.setModel(self.objects)
        data_table(self.table)
        self.table.verticalHeader().setVisible(False)
        self.table.setWordWrap(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.table.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.table.verticalHeader().setSectionResizeMode(QHeaderView.Fixed)
        self.table.verticalHeader().setDefaultSectionSize(22)
        self.table.setAlternatingRowColors(True)
        self.table.setFixedHeight(260)
        hh = self.table.horizontalHeader()
        hh.setFixedHeight(24)
        hh.setResizeContentsPrecision(50)        # width from a few rows: measuring 1,000 took half a second
        hh.setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self._style_columns()
        hh.setSectionsClickable(True)
        hh.setSortIndicatorShown(True)
        hh.setSortIndicator(0, Qt.AscendingOrder)
        hh.sortIndicatorChanged.connect(lambda col, order: self.objects.sort(col, order))
        self.table.selectionModel().selectionChanged.connect(self._objects_picked)
        self.table.doubleClicked.connect(self._object_double_clicked)
        s.add(self.table)
        self.export_btn = button("Export CSV…")
        self.export_btn.clicked.connect(lambda: self.host and self.host.export_csv(self.run))
        self.convert_btn = button("Make layers…", icon="shapes")
        self.convert_btn.clicked.connect(lambda: self.host and self.host.convert(self.run))
        for bt in (self.export_btn, self.convert_btn):
            bt.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            bt.setMinimumWidth(0)
        self.footer = QWidget(self)
        self.footer.setObjectName("sidePanel")
        footer_layout = QGridLayout(self.footer)
        footer_layout.setContentsMargins(14, 6, 14, 6)
        footer_layout.addLayout(row(self.export_btn, self.convert_btn), 0, 0)
        self.status = OneLine("dim")
        self.status.hide()
        footer_layout.addWidget(self.status, 1, 0)
        self.objects_section = s
        self.finish()
        self.set_runs(None, [], None, None)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "footer"):
            self._place_footer()

    def _place_footer(self):
        h = self.footer.sizeHint().height() if not self.footer.isHidden() else 0
        if self.viewportMargins().bottom() != h:
            self.setViewportMargins(0, 0, 0, h)
        self.footer.setGeometry(0, self.height() - h, self.width(), h)

    # ---- what the host gives it
    def set_runs(self, slide, runs, shown, objs):
        """The open slide's finished runs (newest first; None: no slide open), the run shown on the slide, and its
        objects (columns) or None."""
        self._quiet = True
        try:
            self._runs = list(runs)
            self.run_list.clear()
            pick = None
            for r in self._runs:
                scope = " (field of view)" if r["record"].get("region") is not None else ""
                it = QTreeWidgetItem([str(r["id"]), f"{_KIND_TEXT.get(r['kind'], r['kind'])}: {r['title']}{scope}",
                                      _when(r.get("ended") or r["started"])])
                it.setData(0, Qt.UserRole, r["id"])
                it.setToolTip(1, record_text(r))
                self.run_list.addTopLevelItem(it)
                if shown is not None and r["id"] == shown["id"]:
                    pick = it
            if pick is not None:
                self.run_list.setCurrentItem(pick)
        finally:
            self._quiet = False
        none = not self._runs
        self.empty.setText("Open a slide" if slide is None else "No analysis results")
        self.empty.setVisible(none)
        self.run_list.setVisible(not none)
        self.delete_btn.setEnabled(not none)
        self.delete_btn.setToolTip("Delete run\nThe selected result (Del). Ctrl+Z undoes" if not none
                                   else "Delete run\nNo results on this slide")
        self.runs_badge.setText(f"{len(self._runs)}")
        self.summary_section.setVisible(not none)
        self.objects_section.setVisible(not none)
        self.footer.setVisible(not none and shown is not None)
        self._show_run(shown if not none else None, objs)
        self._place_footer()

    OBJ_COL_PX = 92                     # a shape-number column's width (the table scrolls sideways past the panel)

    def _style_columns(self):
        """Column widths after the run changed: a nucleus or phenotype run's three columns share the width; an area
        run's many keep their own and the table scrolls, down and across."""
        hh = self.table.horizontalHeader()
        n = self.objects.columnCount()
        hh.setSectionResizeMode(0, QHeaderView.Fixed)
        hh.resizeSection(0, 52)
        if n <= 3:
            hh.setSectionResizeMode(1, QHeaderView.Stretch)
            hh.setSectionResizeMode(2, QHeaderView.ResizeToContents)
            self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            return
        hh.setSectionResizeMode(1, QHeaderView.Interactive)
        hh.resizeSection(1, 110)
        hh.setSectionResizeMode(2, QHeaderView.Interactive)
        hh.resizeSection(2, 104)
        for c in range(3, n):
            hh.setSectionResizeMode(c, QHeaderView.Interactive)
            hh.resizeSection(c, self.OBJ_COL_PX)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)

    def shapes_ready(self, objs):
        if self.objects.objs is not objs:
            return
        picked = self.selected_objects()
        self._quiet = True
        try:
            self.objects.add_stats()
            self._style_columns()
            self.table.horizontalHeader().setSortIndicator(self.objects.sort_col, self.objects.sort_order)
            sel = QItemSelection()                  # whole rows again (the new columns aren't in them)
            for i in picked:
                r = int(self.objects.row_of[i])
                sel.select(self.objects.index(r, 0), self.objects.index(r, self.objects.columnCount() - 1))
            self.table.selectionModel().select(sel, QItemSelectionModel.ClearAndSelect | QItemSelectionModel.Rows)
        finally:
            self._quiet = False

    def _show_run(self, r, objs):
        self.run = r
        self.status.hide()
        self.locate_btn.setEnabled(False)
        if r is None:
            self.objects.set_run(None, [], [], False, "µm²")
            self._style_columns()
            return
        summ = r.get("summary") or {}
        self.made_with.setText(f"Run {r['id']}: {r['title']}", record_text(r))
        rect = r["record"].get("region")
        scope = "Field of view" if rect is not None else "Whole-slide scope"
        source = r["record"].get("nucleus_source")
        self.scope.setText(scope + (f", {source}" if source else ""))
        self.scope.setToolTip(record_text(r))
        u = summ.get("unit", "µm²")
        big = u == "µm²" and summ.get("total", 0) >= 1e5
        a_unit = "mm²" if big else u
        f = 1e-6 if big else 1.0
        if r["kind"] in runs.AREA_KINDS and summ:
            self.summary.set_rows([a_unit, "Share", "Objects"],
                                  [(c["color"], c["name"], [f"{c['area'] * f:,.2f}", f"{c['share'] * 100:.1f}%",
                                                            f"{c['objects']:,}"]) for c in summ.get("classes", [])])
            self.total.setText(f"Analyzed {summ.get('total', 0) * f:,.2f} {a_unit}")
        elif r["kind"] == "phenotype" and summ:
            self.summary.set_rows(["Nuclei", "Share"], [
                (c["color"], c["name"], [f"{c['count']:,}", f"{c['share']:.1%}"]) for c in summ.get("classes", [])])
            self.total.setText(f"Classified {summ['total']:,} nuclei")
        elif r["kind"] == "nuclei" and summ:
            self.summary.set_rows(["Nuclei"], [(c["color"], c["name"], [f"{c['count']:,}"])
                                               for c in summ.get("classes", [])])
            scope = "Field of view" if r["record"].get("region") is not None else "Tissue searched"
            self.total.setText(f"{scope} {summ.get('total', 0) * f:,.2f} {a_unit}")
        elif r["kind"] == "prediction" and summ and summ.get("method") == "mil":
            pieces = summ.get("pieces") or []
            self.summary.set_rows(["Specific tissue"], [(c["color"], c["name"], [f"{c['share'] * 100:.1f}%"])
                                                        for c in summ.get("classes", [])]
                                  + [(p["color"], p["name"], [f"{p['predicted']} {p['share'] * 100:.1f}%"])
                                     for p in pieces])
            self.total.setText(f"Call: {summ.get('predicted', '?')}"
                               + (f", {len(pieces)} pieces, each below" if pieces else "")
                               + ", colored: tissue specific to a value"
                               + (", trained on this slide: optimistic" if summ.get("trained_on") else ""))
        elif r["kind"] == "prediction" and summ:
            pieces = summ.get("pieces") or []
            self.summary.set_rows(["Probability"], [(c["color"], c["name"], [f"{c['prob'] * 100:.0f}%"])
                                                    for c in summ.get("classes", [])]
                                  + [(p["color"], p["name"], [f"{p['predicted']} {p['prob'] * 100:.0f}%"])
                                     for p in pieces])
            self.total.setText(f"Predicted: {summ.get('predicted', '?')}"
                               + (f", {len(pieces)} pieces, each below" if pieces else "")
                               + ", red regions pushed towards it")
        else:
            self.summary.set_rows([], [])
            self.total.setText("Similar tissue: a heat map only" if r["kind"] == "similar"
                               else "PCA colors: no classes to count")
        classes = summ.get("classes", [])
        mpp = ((r.get("record") or {}).get("slide") or {}).get("mpp")
        self.objects.set_run(objs, [c["name"] for c in classes], [c["color"] for c in classes],
                             r["kind"] in runs.POINT_KINDS, u, mpp)
        self._style_columns()
        self._quiet = True
        try:
            self.only.clear()
            self.only.addItem("All classes")
            for c in classes:
                self.only.addItem(swatch_icon(c["color"], 10), c["name"])
        finally:
            self._quiet = False
        has = objs is not None
        for w in (self.only, self.table, self.export_btn):
            w.setEnabled(has or w is self.export_btn)
        pic = r["kind"] in runs.PICTURE_KINDS
        self.export_btn.setEnabled(not pic)
        self.export_btn.setToolTip("Export CSV\nSummary and objects" if not pic
                                   else "Export CSV\nA picture only: nothing to count")
        points = r["kind"] in ("nuclei", "phenotype")
        self.convert_btn.setText("Add to Cells" if points else "Make layers…")
        self.convert_btn.setEnabled(has and not pic)
        self.convert_btn.setToolTip("Add to Cells\nThese nuclei as a class of their own" if r["kind"] == "nuclei"
                                    else "Add to Cells\nPredicted classes onto dots. Hand labels kept"
                                    if r["kind"] == "phenotype"
                                    else "Make layers\nTicked classes as editable layers" if r["kind"] in runs.AREA_KINDS
                                    else "Make layers\nA picture only: no classes")
        self.objects_section.setVisible(True)

    def say(self, text, tip=""):
        if text:
            sessionlog.log("message", f"Review tab: {text}" + (f" ({tip})" if tip else ""))
        self.status.setText(text, tip)
        self.status.setVisible(bool(text))
        self._place_footer()

    # ---- choices
    def _run_picked(self, cur, _prev):
        if self._quiet or cur is None or self.host is None:
            return
        self.host.select_run(int(cur.data(0, Qt.UserRole)))

    def _delete_current(self):
        it = self.run_list.currentItem()
        if it is not None and self.host is not None:
            self.host.delete_run(int(it.data(0, Qt.UserRole)))

    def _run_menu(self, pos):
        it = self.run_list.itemAt(pos)
        if it is None or self.host is None:
            return
        rid = int(it.data(0, Qt.UserRole))
        menu = QMenu(self)
        menu.addAction("Delete run…", lambda: self.host.delete_run(rid))
        menu.exec(self.run_list.viewport().mapToGlobal(pos))

    def _only_changed(self, i):
        if self._quiet:
            return
        self.objects.set_only(None if i <= 0 else i - 1)
        self._objects_picked()

    def selected_objects(self):
        return sorted({int(ix.data(ObjectModel.OBJ)) for ix in self.table.selectionModel().selectedRows()})

    def _objects_picked(self, *_):
        if self._quiet or self.host is None:
            return
        selected = self.selected_objects()
        self.locate_btn.setEnabled(len(selected) == 1)
        self.host.objects_selected(selected)

    def _locate_object(self):
        selected = self.selected_objects()
        if self.host is not None and len(selected) == 1:
            self.host.zoom_to_object(selected[0])

    def _object_double_clicked(self, ix):
        if self.host is not None and ix.isValid():
            self.host.zoom_to_object(int(ix.data(ObjectModel.OBJ)))

    def select_objects(self, idx, mode="replace"):
        """Objects picked on the slide: their rows selected (shown, scrolled to). `mode`: replace, add, toggle."""
        idx = [int(i) for i in idx]
        if self.objects.only is not None and any(self.objects.row_of[i] < 0 for i in idx):
            self.only.setCurrentIndex(0)              # (the class shown didn't hold it: all classes)
        sm = self.table.selectionModel()
        flags = QItemSelectionModel.Rows | (QItemSelectionModel.ClearAndSelect if mode == "replace"
                                            else QItemSelectionModel.Toggle if mode == "toggle"
                                            else QItemSelectionModel.Select)
        sel = QItemSelection()
        for i in idx:
            r = int(self.objects.row_of[i])
            if r >= 0:
                sel.select(self.objects.index(r, 0), self.objects.index(r, self.objects.columnCount() - 1))
        if mode == "replace" and not idx:
            sm.clearSelection()
        else:
            sm.select(sel, flags)
        if idx and self.objects.row_of[idx[-1]] >= 0:
            self.table.scrollTo(self.objects.index(int(self.objects.row_of[idx[-1]]), 0))


_KIND_TEXT = dict(runs.KINDS)
