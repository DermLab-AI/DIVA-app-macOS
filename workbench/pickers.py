"""Pop-up pickers: saved models, annotation layers, classes, slides, and the Analysis runs window."""

import time

from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QKeySequence, QShortcut
from PySide6.QtWidgets import (QCheckBox, QHBoxLayout, QHeaderView, QLineEdit, QTreeWidget, QTreeWidgetItem,
                               QVBoxLayout)

from . import icons, theme, widgets
from .chrome import PanelDialog
from .slide_database import SlideDatabase
from .widgets import _menu, button, data_table, label, row, swatch_icon


READY_MADE = ("cells",)


def model_state(m):
    """A model's state in a word or two: Ready (runs without training), Trained, Needs retraining, Not trained."""
    if m.get("kind") in READY_MADE and not m.get("trained"):
        return "Ready"
    if m.get("trained"):
        return "Needs retraining" if m.get("stale") else "Trained"
    return "Not trained"


def model_runnable(m):
    return m.get("kind") in READY_MADE or bool(m.get("trained") and m.get("head") is not None)


def model_score(m):
    """A model's score on what it was checked on, 0 to 1, or None."""
    met = m.get("metrics") or {}
    return met.get("f1") if met.get("f1") is not None else met.get("accuracy")


class FindNucleiDialog(PanelDialog):
    """Find nuclei on N slides: where, how finely, and how far apart. `layers`: the open slide's layers with shapes,
    or None when the slides aren't just the open one (then whole slides)."""

    def __init__(self, slides, model, layers=None, parent=None):
        super().__init__(parent)
        from . import nuclei
        n = len(slides)
        self.setWindowTitle(f"Find nuclei on {n} slides" if n != 1 else f"Find nuclei on {slides[0].name}")
        self.setFixedWidth(440)
        v = QVBoxLayout(self.body)
        v.setContentsMargins(20, 4, 20, 16)
        v.setSpacing(10)
        self.scope = widgets._slim_combo([])
        self.scope.addItem("Entire slide" if n == 1 else "Entire slides", "slide")
        if layers is not None:
            self.scope.addItem("Current field of view", "view")
            for name in dict.fromkeys(layers):
                self.scope.addItem(f"Layer: {name}", f"layer:{name}")
        self.scope.setToolTip("Scope\nWhole slide, what is in view, or an annotation layer")
        v.addLayout(widgets.form_row("Where", self.scope))
        self.detail = widgets._slim_combo([])
        for text, um in nuclei.DETAILS:
            self.detail.addItem(f"{text} ({um:g} µm/px)", um)
        self.detail.setCurrentIndex(max(0, self.detail.findData(nuclei.model_mpp(model))))
        self.detail.setToolTip(nuclei.DETAIL_TIP)
        v.addLayout(widgets.form_row("Detail", self.detail))
        self.dist = widgets.SliderRow("Min. distance", 0, nuclei.MIN_DIST_MAX, model.get("min_dist") or 0, 0.5,
                                      suffix=" µm", decimals=1, zero="Off")
        self.dist.setToolTip("Min. distance\nOf two nuclei closer than this, the likelier stays")
        v.addWidget(self.dist)
        d = nuclei.BY_KEY[model.get("detector") or nuclei.DEFAULT]
        note = label(f"Uses {d['name']}. Each run's dots become a new class in Label.", "dim", wrap=True)
        note.setToolTip(f"{d['about']}\nLicense: {d['licence']}\n{d.get('credits', '')}")
        v.addWidget(note)
        v.addSpacing(4)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel = button("Cancel")
        cancel.clicked.connect(self.reject)
        self.ok = button("Find nuclei", primary=True)
        self.ok.setDefault(True)
        self.ok.clicked.connect(self.accept)
        buttons.addWidget(cancel)
        buttons.addWidget(self.ok)
        v.addLayout(buttons)

    def values(self):
        """(where, µm/px, least distance in µm)."""
        return (self.scope.currentData(), self.detail.currentData(),
                round(self.dist.slider.value() * self.dist.step, 1))


class _ModelItem(QTreeWidgetItem):
    """A row that sorts by its values (dates and scores), not by their text."""

    def __lt__(self, other):
        col = self.treeWidget().sortColumn()
        a, b = self.data(col, Qt.UserRole), other.data(col, Qt.UserRole)
        return a < b if a is not None and b is not None else self.text(col).casefold() < other.text(col).casefold()


class ModelsWindow(PanelDialog):
    """Every saved model, by type: open, rename, duplicate or delete them (several at once). `tab`
    is the Train tab, which does the work, so everything here can be undone there too (Ctrl+Z)."""
    NAME, TYPE, STATE, SCORE, TRAINED = range(5)

    def __init__(self, tab, parent=None):
        super().__init__(parent, resizable=True)
        self.tab = tab
        self._filling = False
        self.setWindowTitle("Models")
        self.setModal(False)
        self.resize(860, 520)
        v = QVBoxLayout(self.body)
        v.setContentsMargins(14, 4, 14, 14)
        v.setSpacing(10)
        self.search = QLineEdit()
        self.search.setObjectName("search")
        self.search.setPlaceholderText("Search models")
        self.search.addAction(icons.icon("search", 16), QLineEdit.LeadingPosition)
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(lambda _t: self._filter())
        v.addWidget(self.search)
        mid = QHBoxLayout()
        mid.setSpacing(10)
        self.types = QTreeWidget()
        self.types.setObjectName("folders")
        self.types.setHeaderHidden(True)
        self.types.setRootIsDecorated(False)
        self.types.setIndentation(0)
        self.types.setFixedWidth(210)
        for kind, name in [(None, "All models")] + [(k, n) for k, n, *_ in tab.TYPES]:
            it = QTreeWidgetItem(self.types, [name])
            it.setData(0, Qt.UserRole, kind)
            it.setData(0, Qt.UserRole + 1, name)
        self.types.setCurrentItem(self.types.topLevelItem(0))
        self.types.currentItemChanged.connect(lambda *_: self._filter())
        mid.addWidget(self.types)
        self.list = data_table(QTreeWidget())
        self.list.setHeaderLabels(["NAME", "TYPE", "STATE", "SCORE", "TRAINED"])
        self.list.setRootIsDecorated(False)
        self.list.setIndentation(0)
        self.list.setSelectionMode(QTreeWidget.ExtendedSelection)
        self.list.setEditTriggers(QTreeWidget.EditKeyPressed)          # F2 renames; a double click opens
        self.list.setSortingEnabled(True)
        self.list.sortByColumn(self.TRAINED, Qt.DescendingOrder)
        hd = self.list.header()
        hd.setStretchLastSection(False)
        hd.setSectionResizeMode(self.NAME, QHeaderView.Stretch)
        for col in (self.TYPE, self.STATE, self.SCORE, self.TRAINED):
            hd.setSectionResizeMode(col, QHeaderView.ResizeToContents)
        self.list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self._menu)
        self.list.itemDoubleClicked.connect(lambda it, _c: self._open(it))
        self.list.itemSelectionChanged.connect(self._refresh_buttons)
        self.list.itemChanged.connect(self._renamed)
        mid.addWidget(self.list, 1)
        v.addLayout(mid, 1)
        foot = QHBoxLayout()
        foot.setSpacing(8)
        self.count = label("", "dim")
        foot.addWidget(self.count, 1)
        self.delete_btn = button("Delete")
        self.delete_btn.setToolTip("Delete the selected models")
        self.delete_btn.clicked.connect(self._delete)
        self.open_btn = button("Open", primary=True)
        self.open_btn.setToolTip("Open\nIn the Train tab")
        self.open_btn.clicked.connect(lambda: self._open())
        foot.addWidget(self.delete_btn)
        foot.addWidget(self.open_btn)
        v.addLayout(foot)
        for keys, act in ((QKeySequence(Qt.Key_Delete), self._delete), (QKeySequence(Qt.Key_Return), self._open),
                          (QKeySequence(Qt.Key_Enter), self._open)):
            sc = QShortcut(keys, self.list, act)
            sc.setContext(Qt.WidgetShortcut)
        QShortcut(QKeySequence(QKeySequence.Undo), self, lambda: self.tab.host.w.undo())
        QShortcut(QKeySequence(QKeySequence.Redo), self, lambda: self.tab.host.w.redo())
        self._later = QTimer(self, singleShot=True, interval=0)      # (never while a row's editor closes)
        self._later.timeout.connect(self.refresh)
        self.refresh()

    def _state(self):
        return ([(id(m), m["name"], model_state(m), model_score(m), m.get("trained_at")) for m in self.tab.models],
                id(self.tab.model))

    def refresh_soon(self):
        """The Train tab changed: show it, if the models did."""
        if self._state() != self._shown:
            self._later.start()
        else:
            self._refresh_buttons()

    def refresh(self):
        """The models as they are now, keeping what is selected."""
        self._shown = self._state()
        chosen = {id(m) for m in self.selected()} or {id(self.tab.model)}
        self._filling = True
        self._models = list(self.tab.models)           # (rows keep an index: Qt would hand back a copy of a dict)
        self.list.setSortingEnabled(False)
        self.list.clear()
        colors = {"Ready": theme.OK, "Trained": theme.OK, "Needs retraining": theme.WARN}
        for k, m in enumerate(self._models):
            state, score, when = model_state(m), model_score(m), m.get("trained_at")
            it = _ModelItem([m["name"], self.tab._type_name(m.get("kind", "quick")), state,
                             f"{score * 100:.0f}%" if score is not None else "",
                             time.strftime("%d %b %Y", time.localtime(when)).lstrip("0") if when else ""])
            it.setData(self.SCORE, Qt.UserRole, float(score) if score is not None else -1.0)
            it.setData(self.TRAINED, Qt.UserRole, float(when or 0) + k * 1e-6)       # (never trained: the newest first)
            it.setData(self.NAME, Qt.UserRole + 1, k)
            it.setFlags(it.flags() | Qt.ItemIsEditable)
            it.setForeground(self.STATE, QColor(colors.get(state, theme.TEXT_FAINT)))
            if m is self.tab.model:
                f = it.font(self.NAME)
                f.setWeight(QFont.DemiBold)
                it.setFont(self.NAME, f)
                it.setToolTip(self.NAME, f"{m['name']}\nOpen in the Train tab")
            self.list.addTopLevelItem(it)
            it.setSelected(id(m) in chosen)
        self.list.setSortingEnabled(True)
        for i in range(self.types.topLevelItemCount()):
            it = self.types.topLevelItem(i)
            kind = it.data(0, Qt.UserRole)
            n = sum(kind is None or m.get("kind") == kind for m in self._models)
            it.setText(0, f"{it.data(0, Qt.UserRole + 1)}  ({n})")
        self._filling = False
        self._filter()

    def _rows(self):
        return [self.list.topLevelItem(i) for i in range(self.list.topLevelItemCount())]

    def _model(self, it):
        return self._models[it.data(self.NAME, Qt.UserRole + 1)]

    def selected(self):
        """The selected models that are showing: a hidden one is never opened or deleted."""
        return [self._model(it) for it in self._rows() if it.isSelected() and not it.isHidden()]

    def _filter(self):
        words = self.search.text().casefold().split()
        now = self.types.currentItem()
        kind = now.data(0, Qt.UserRole) if now is not None else None
        for it in self._rows():
            hay = f"{it.text(self.NAME)} {it.text(self.TYPE)} {it.text(self.STATE)}".casefold()
            it.setHidden((kind is not None and self._model(it).get("kind") != kind) or not all(w in hay for w in words))
        self.list.setColumnHidden(self.TYPE, kind is not None)
        self._refresh_buttons()

    def _refresh_buttons(self):
        if self._filling:
            return
        n, shown, free = len(self.selected()), sum(not it.isHidden() for it in self._rows()), not self.tab._busy
        self.count.setText("A model is working" if not free else f"{n} selected" if n > 1
                           else f"{shown} model{'s' if shown != 1 else ''}")
        self.open_btn.setEnabled(free and n == 1)
        self.delete_btn.setEnabled(free and n > 0)

    def _open(self, it=None):
        m = self._model(it) if it is not None else (self.selected() + [None])[0] if len(self.selected()) == 1 else None
        if m is not None and not self.tab._busy:
            self.close()
            self.tab._open_picked(m)

    def _delete(self):
        if self.tab._busy or not self.selected():
            return
        self.tab.delete_models(self.selected(), parent=self)

    def _renamed(self, it, col):
        if self._filling or col != self.NAME:
            return
        m, name = self._model(it), it.text(self.NAME).strip()
        if name and name != m["name"] and not self.tab._busy:
            self.tab.rename_to(m, name)
        self._later.start()

    def menu_entries(self):
        ms, free = self.selected(), not self.tab._busy
        one = ms[0] if len(ms) == 1 else None
        return [("Open", self._open, bool(one) and free),
                None,
                ("Rename", lambda: self.list.editItem(self._item(one), self.NAME), bool(one) and free),
                ("Duplicate", lambda: self.tab.duplicate_model(m=one), bool(one) and free),
                None,
                (f"Delete {len(ms)} models" if len(ms) > 1 else "Delete model", self._delete, bool(ms) and free)]

    def _item(self, m):
        return next(it for it in self._rows() if self._model(it) is m)

    def _menu(self, pos):
        if self.selected():
            _menu(self, self.menu_entries(), self.tab.message.emit).exec(self.list.viewport().mapToGlobal(pos))


class LayerPicker(PanelDialog):
    """Which annotation layers a class learns from: every layer of the library's slides under its slide, by ID
    (names and colors may repeat across slides), ticked when linked; a layer linked to another class says so.
    A search box (layer or slide name) and "Training slides only"."""

    def __init__(self, catalog, classes, ci, training, parent=None):
        super().__init__(parent, resizable=True)
        self.setObjectName("dialog")
        c = classes[ci]
        self.setWindowTitle(f"Layers for '{c['name']}'")
        self.resize(560, 600)
        mine = set(c.get("layers") or [])
        other = {lid: o["name"] for k, o in enumerate(classes) if k != ci for lid in o.get("layers") or []}
        train = {id(s) for s in training}
        v = QVBoxLayout(self.body)
        v.setContentsMargins(16, 4, 16, 16)
        v.setSpacing(10)
        v.addWidget(label(f"Tick the layers '{c['name']}' learns from. Only those on the training slides are used.",
                          "dim", wrap=True))
        top = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setObjectName("search")
        self.search.setPlaceholderText("Search layers or slides")
        self.search.addAction(icons.icon("search", 16), QLineEdit.LeadingPosition)
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._filter)
        top.addWidget(self.search, 1)
        self.only_training = QCheckBox("Training slides only")
        self.only_training.setChecked(bool(train))
        self.only_training.setEnabled(bool(train))
        self.only_training.toggled.connect(lambda _v: self._filter(self.search.text()))
        top.addWidget(self.only_training)
        v.addLayout(top)
        self.tree = data_table(QTreeWidget())
        self.tree.setColumnCount(3)
        self.tree.setHeaderLabels(["LAYER", "ID", "SHAPES"])
        self.tree.setUniformRowHeights(True)
        hd = self.tree.header()
        hd.setStretchLastSection(False)
        hd.setSectionResizeMode(0, QHeaderView.Stretch)
        for col, w in ((1, 64), (2, 72)):
            hd.setSectionResizeMode(col, QHeaderView.Interactive)
            hd.resizeSection(col, w)
        v.addWidget(self.tree, 1)
        self.layer_items = []
        rows = sorted(catalog, key=lambda e: (id(e[0]) not in train, e[0].name.casefold()))
        for s, layers in rows:
            st = QTreeWidgetItem(self.tree, [s.name, "", ""])
            st.setData(0, Qt.UserRole + 2, id(s) in train)
            st.setToolTip(0, s.name + ("  (a training slide)" if id(s) in train else ""))
            if id(s) in train:
                f = st.font(0)
                f.setWeight(QFont.DemiBold)
                st.setFont(0, f)
            for lid, name, color, shapes in layers:
                note = f"   in '{other[lid]}'" if lid in other else ""
                it = QTreeWidgetItem(st, [name + note, str(lid), f"{shapes:,}"])
                it.setIcon(0, swatch_icon(color, 12))
                it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
                it.setCheckState(0, Qt.Checked if lid in mine else Qt.Unchecked)
                it.setData(0, Qt.UserRole, lid)
                it.setTextAlignment(1, Qt.AlignRight | Qt.AlignVCenter)
                it.setTextAlignment(2, Qt.AlignRight | Qt.AlignVCenter)
                if not shapes:
                    for col in range(3):
                        it.setForeground(col, QColor(theme.TEXT_FAINT))
                self.layer_items.append(it)
            st.setExpanded(True)
        self.tree.itemChanged.connect(lambda *_: self._count())
        foot = QHBoxLayout()
        self.count = label("", "dim")
        foot.addWidget(self.count, 1)
        cancel = button("Cancel")
        cancel.clicked.connect(self.reject)
        ok = button("Use these layers", primary=True)
        ok.clicked.connect(self.accept)
        foot.addWidget(cancel)
        foot.addWidget(ok)
        v.addLayout(foot)
        self._filter("")
        self._count()

    def chosen(self):
        return [int(it.data(0, Qt.UserRole)) for it in self.layer_items if it.checkState(0) == Qt.Checked]

    def _count(self):
        n = len(self.chosen())
        self.count.setText(f"{n} layer{'s' if n != 1 else ''} linked")

    def _filter(self, text):
        words = text.casefold().split()
        only = self.only_training.isChecked()
        for i in range(self.tree.topLevelItemCount()):
            st = self.tree.topLevelItem(i)
            shown = 0
            for k in range(st.childCount()):
                it = st.child(k)
                hay = f"{it.text(0)} {st.text(0)} {it.text(1)}".casefold()
                hide = bool(words) and not all(w in hay for w in words)
                it.setHidden(hide)
                shown += not hide
            st.setHidden(shown == 0 or (only and not st.data(0, Qt.UserRole + 2)))


class ClassPicker(PanelDialog):
    """Tick the classes of a run to make into layers."""

    def __init__(self, parent, classes, title="Make layers"):
        super().__init__(parent)
        self.setWindowTitle(title)
        v = QVBoxLayout(self.body)
        v.setContentsMargins(18, 4, 18, 16)
        v.setSpacing(10)
        v.addWidget(label("Each ticked class becomes its own layer.", "dim"))
        self.boxes = []
        for c in classes:
            b = QCheckBox(c["name"])
            b.setIcon(swatch_icon(c["color"], 12))
            b.setChecked(False)
            b.setEnabled(c.get("objects", 1) > 0)
            v.addWidget(b)
            self.boxes.append(b)
        ok, cancel = button("Make layers", primary=True), button("Cancel")
        ok.clicked.connect(self.accept)
        cancel.clicked.connect(self.reject)
        v.addLayout(row(None, cancel, ok))

    def picked(self):
        return [i for i, b in enumerate(self.boxes) if b.isChecked()]


class RunsWindow(PanelDialog):
    """Analysis > Analysis runs: every run on every slide, newest first, running and failed ones too, with what went
    wrong. `rows_provider()` gives [(id, slide, type, made with, started, time, status, message)]."""

    def __init__(self, parent=None):
        super().__init__(parent, resizable=True)
        self.setWindowTitle("Analysis runs")
        self.setModal(False)
        self.resize(860, 420)
        self.rows_provider = lambda: []
        v = QVBoxLayout(self.body)
        v.setContentsMargins(14, 4, 14, 14)
        v.setSpacing(8)
        self.count = label("", "dim")
        v.addWidget(self.count)
        self.list = data_table(QTreeWidget())
        self.list.setHeaderLabels(["#", "SLIDE", "TYPE", "MADE WITH", "STARTED", "TIME", "STATUS"])
        self.list.setRootIsDecorated(False)
        self.list.setIndentation(0)
        self.list.setAlternatingRowColors(True)
        hd = self.list.header()
        for i in range(7):
            hd.setSectionResizeMode(i, QHeaderView.ResizeToContents)
        hd.setSectionResizeMode(6, QHeaderView.Stretch)
        v.addWidget(self.list, 1)

    def refresh(self):
        rows = self.rows_provider()
        self.list.clear()
        colors = {"running": theme.WARN if hasattr(theme, "WARN") else theme.TEXT, "failed": theme.ERROR,
                  "cancelled": theme.TEXT_FAINT}
        for rid, slide, kind, title, started, secs, status, msg in rows:
            it = QTreeWidgetItem([str(rid), slide, kind, title, started, secs,
                                  status + (f": {msg}" if msg else "")])
            if status.lower() in colors:
                it.setForeground(6, QColor(colors[status.lower()]))
            it.setToolTip(6, msg or status)
            self.list.addTopLevelItem(it)
        n = len(rows)
        run_n = sum(1 for r in rows if r[6] == "Running")
        bad = sum(1 for r in rows if r[6] in ("Failed", "Canceled"))
        self.count.setText(f"{n} run{'s' if n != 1 else ''}" + (f", {run_n} running" if run_n else "")
                           + (f", {bad} failed or canceled" if bad else ""))


class SlidePicker(PanelDialog):
    """Choose slides from the whole library: the database's folder tree with every slide under its folder, a
    tick box on each (a folder's box ticks or clears all the slides shown under it), a search box that
    matches like the slide search (name, format, scanner, folder; every word), Tick all shown, Clear, and a
    running count."""

    def __init__(self, roots, chosen=(), parent=None, from_db=None):
        super().__init__(parent, resizable=True)
        self.setObjectName("dialog")
        self.setWindowTitle("Choose slides")
        self.resize(520, 640)
        self._busy = False
        want = {id(x) for x in chosen}
        v = QVBoxLayout(self.body)
        v.setContentsMargins(16, 4, 16, 16)
        v.setSpacing(10)
        self.search = QLineEdit()
        self.search.setObjectName("search")
        self.search.setPlaceholderText("Search slides")
        self.search.setToolTip("Search by name, format, scanner or folder")
        self.search.addAction(icons.icon("search", 16), QLineEdit.LeadingPosition)
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._filter)
        v.addWidget(self.search)
        self.tree = QTreeWidget()
        self.tree.setObjectName("folders")
        self.tree.setHeaderHidden(True)
        self.tree.setIndentation(16)
        self.tree.setIconSize(QSize(14, 14))
        self.tree.setUniformRowHeights(True)
        v.addWidget(self.tree, 1)
        self.slide_items = []
        fold = icons.icon("folder", 14, theme.TEXT_DIM)

        def add(parent, node, path):
            it = QTreeWidgetItem(parent, [node["name"]])
            it.setIcon(0, fold)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(0, Qt.Unchecked)
            path = path + (node["name"],)
            for child in node.get("children", []):
                add(it, child, path)
            for sl in node.get("slides", []):
                si = QTreeWidgetItem(it, [sl.name])
                si.setFlags(si.flags() | Qt.ItemIsUserCheckable)
                si.setCheckState(0, Qt.Checked if id(sl) in want else Qt.Unchecked)
                si.setData(0, Qt.UserRole, sl)
                si.setData(0, Qt.UserRole + 1, path)
                si.setToolTip(0, str(getattr(sl, "path", sl.name)))
                self.slide_items.append(si)
            return it

        self.tree.blockSignals(True)
        for node in roots:
            add(self.tree, node, ())
        self.tree.blockSignals(False)
        self.tree.itemChanged.connect(self._changed)
        for i in range(self.tree.topLevelItemCount()):
            self.tree.topLevelItem(i).setExpanded(True)
        self._sync_folders()
        foot = QHBoxLayout()
        foot.setSpacing(8)
        tick = button("Tick all shown")
        tick.setToolTip("Tick every slide the search shows")
        tick.clicked.connect(lambda: self._set_many(self._shown(), True))
        clear = button("Clear")
        clear.clicked.connect(lambda: self._set_many(self.slide_items, False))
        self.count = label("", "faint")
        foot.addWidget(tick)
        foot.addWidget(clear)
        if from_db is not None:                         # the slides selected in the database panel
            db = button("From database")
            db.setToolTip("From database\nThe slides selected there (none: all it shows)")
            db.clicked.connect(lambda: self.tick_only(from_db()))
            foot.addWidget(db)
        foot.addStretch()
        foot.addWidget(self.count)
        v.addLayout(foot)
        btns = QHBoxLayout()
        btns.addStretch()
        cancel = button("Cancel")
        cancel.clicked.connect(self.reject)
        self.ok = button("Use these slides", primary=True)
        self.ok.clicked.connect(self.accept)
        btns.addWidget(cancel)
        btns.addWidget(self.ok)
        v.addLayout(btns)
        self._update_count()

    def chosen(self):
        return [it.data(0, Qt.UserRole) for it in self.slide_items if it.checkState(0) == Qt.Checked]

    def _shown(self):
        return [it for it in self.slide_items if not it.isHidden()]

    def tick_only(self, slides):
        """Tick exactly these slides (others cleared)."""
        want = {id(x) for x in slides}
        self._busy = True
        for it in self.slide_items:
            it.setCheckState(0, Qt.Checked if id(it.data(0, Qt.UserRole)) in want else Qt.Unchecked)
        self._busy = False
        self._sync_folders()
        self._update_count()

    def _set_many(self, items, on):
        self._busy = True
        for it in items:
            it.setCheckState(0, Qt.Checked if on else Qt.Unchecked)
        self._busy = False
        self._sync_folders()
        self._update_count()

    def _changed(self, item, _col):
        if self._busy:
            return
        if item.data(0, Qt.UserRole) is None:          # a folder: tick or clear the slides shown under it
            on = item.checkState(0) != Qt.Unchecked
            under = []

            def walk(it):
                for k in range(it.childCount()):
                    c = it.child(k)
                    if c.data(0, Qt.UserRole) is not None:
                        if not c.isHidden():
                            under.append(c)
                    else:
                        walk(c)
            walk(item)
            self._set_many(under, on)
            return
        self._sync_folders()
        self._update_count()

    def _sync_folders(self):
        """Each folder's box: ticked when all its slides are, part-ticked when some are."""
        self._busy = True

        def walk(it):
            n = on = 0
            for k in range(it.childCount()):
                c = it.child(k)
                if c.data(0, Qt.UserRole) is not None:
                    n += 1
                    on += c.checkState(0) == Qt.Checked
                else:
                    a, b = walk(c)
                    n, on = n + a, on + b
            if it.data(0, Qt.UserRole) is None:
                it.setCheckState(0, Qt.Unchecked if on == 0 else Qt.Checked if on == n else Qt.PartiallyChecked)
            return n, on
        for i in range(self.tree.topLevelItemCount()):
            walk(self.tree.topLevelItem(i))
        self._busy = False

    def _filter(self, text):
        words = text.casefold().split()
        for it in self.slide_items:
            st = SlideDatabase._search_text(it.data(0, Qt.UserRole), it.data(0, Qt.UserRole + 1) or ())
            it.setHidden(bool(words) and not SlideDatabase._matches(st, words))

        def walk(it):                                   # a folder shows when something under it does
            any_shown = False
            for k in range(it.childCount()):
                c = it.child(k)
                if c.data(0, Qt.UserRole) is None:
                    any_shown |= walk(c)
                else:
                    any_shown |= not c.isHidden()
            it.setHidden(not any_shown and bool(words))
            if words and any_shown:
                it.setExpanded(True)
            return any_shown
        for i in range(self.tree.topLevelItemCount()):
            walk(self.tree.topLevelItem(i))
        self._update_count()

    def _update_count(self):
        n, total = len(self.chosen()), len(self.slide_items)
        shown = len(self._shown())
        extra = f", {shown:,} shown" if shown != total else ""
        self.count.setText(f"{n:,} of {total:,} chosen{extra}")
        self.ok.setEnabled(n > 0)
        self.ok.setText(f"Use {n:,} slide{'s' if n != 1 else ''}" if n else "Use these slides")
