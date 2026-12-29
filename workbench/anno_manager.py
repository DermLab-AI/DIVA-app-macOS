"""The annotations manager: the annotation layers of any number of slides in one window (database list or folder,
right-click, Manage annotations…).

One table, one row per layer: its slide, layer ID, color and name, shapes, area and a Shown box. It starts sorted by
slide (each slide's layers in their own order); click any header to sort by that instead. Layers are told apart by
ID, so layers of different slides (or of one slide) may share a name and color. The search box filters by layer or
slide name; "Select layers named …" picks one name on every slide. Rename, merge (several layers of a slide into
one), change color, show / hide, delete, copy to other slides (as new layers) and export GeoJSON work on the
selected layers.

Every change goes through each slide's own annotation document (main window: annotation_doc), so each slide gets one
undo step (Ctrl+Z on that slide), open slides update at once and everything is saved as usual."""
import json
from pathlib import Path

from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QAbstractItemView, QDialog, QHBoxLayout, QHeaderView,
                               QLineEdit, QTreeWidget, QTreeWidgetItem, QVBoxLayout)

from . import annotations as anno, icons, theme
from . import chrome, exports
from .chrome import PanelDialog
from .widgets import _menu, _pick_colour, button, data_table, label, swatch_icon

C_SLIDE, C_ID, C_NAME, C_SHAPES, C_AREA, C_PERIM, C_SHOWN = range(7)
HEADERS = ["SLIDE", "LAYER ID", "LAYER", "SHAPES", "AREA mm²", "PERIMETER mm", "SHOWN"]
REF = Qt.UserRole                       # (slide, doc, layer) of a row
KEY = Qt.UserRole + 1                   # sort value of a cell


def _cf(name):
    return " ".join(str(name).split()).casefold()


class _Item(QTreeWidgetItem):
    """Sorts by each cell's sort value (numbers as numbers; a slide by name, then its own layer order)."""

    def __lt__(self, other):
        col = self.treeWidget().sortColumn() if self.treeWidget() else 0
        a, b = self.data(col, KEY), other.data(col, KEY)
        if a is not None and b is not None:
            return a < b
        return self.text(col).casefold() < other.text(col).casefold()


def _area_text(mm2):
    if not mm2:
        return "—"
    return f"{mm2:.4f}" if mm2 < 10 else f"{mm2:,.2f}"


class AnnotationManager(PanelDialog):
    """`host`: the main window, for annotation_doc(slide), save_annotations, _show_doc / active (refresh the open
    slide) and the library (slide picker for Copy to slides)."""
    changed = Signal()

    def __init__(self, slides, host, parent=None):
        super().__init__(parent, resizable=True)
        self.slides, self.host = list(slides), host
        self.setObjectName("dialog")
        self.setWindowTitle("Annotations")
        self.resize(860, 600)
        v = QVBoxLayout(self.body)
        v.setContentsMargins(16, 4, 16, 16)
        v.setSpacing(10)
        head = QHBoxLayout()
        self.title = label("", "kvValue")
        head.addWidget(self.title)
        head.addStretch()
        self.search = QLineEdit()
        self.search.setObjectName("search")
        self.search.setPlaceholderText("Search layers or slides")
        self.search.addAction(icons.icon("search", 16), QLineEdit.LeadingPosition)
        self.search.setClearButtonEnabled(True)
        self.search.setFixedWidth(240)
        self.search.textChanged.connect(self._filter)
        head.addWidget(self.search)
        v.addLayout(head)

        lt = self.layer_table = self.tree = data_table(QTreeWidget())
        lt.setColumnCount(len(HEADERS))
        lt.setHeaderLabels(HEADERS)
        lt.setRootIsDecorated(False)
        lt.setIndentation(0)
        lt.setUniformRowHeights(True)
        lt.setSelectionMode(QAbstractItemView.ExtendedSelection)
        lt.setIconSize(QSize(12, 12))
        lt.setContextMenuPolicy(Qt.CustomContextMenu)
        lt.setSortingEnabled(True)
        lt.sortByColumn(C_SLIDE, Qt.AscendingOrder)
        hd = lt.header()
        hd.setStretchLastSection(False)
        hd.setSectionsMovable(False)
        hd.setSectionResizeMode(C_NAME, QHeaderView.Stretch)
        for c, w in ((C_SLIDE, 230), (C_ID, 84), (C_SHAPES, 76), (C_AREA, 104), (C_PERIM, 120), (C_SHOWN, 64)):
            hd.setSectionResizeMode(c, QHeaderView.Interactive)
            hd.resizeSection(c, w)
        for c in (C_SHAPES, C_AREA, C_PERIM):
            lt.headerItem().setTextAlignment(c, Qt.AlignRight | Qt.AlignVCenter)
        lt.itemSelectionChanged.connect(self._sync_buttons)
        lt.itemChanged.connect(self._shown_ticked)
        lt.customContextMenuRequested.connect(self._context_menu)
        v.addWidget(lt, 1)

        row1 = QHBoxLayout()
        row1.setSpacing(6)
        self.b_rename = button("Rename…")
        self.b_merge = button("Merge into one…")
        self.b_colour = button("Color…")
        self.b_show = button("Show / hide")
        self.b_copy = button("Copy to slides…")
        self.b_export = button("Export GeoJSON…")
        self.b_delete = button("Delete…")
        for b, f in ((self.b_rename, self.rename), (self.b_merge, self.merge), (self.b_colour, self.recolour),
                     (self.b_show, self.toggle_shown), (self.b_copy, self.copy_to_slides),
                     (self.b_export, self.export), (self.b_delete, self.delete)):
            b.clicked.connect(f)
            row1.addWidget(b)
        row1.addStretch()
        v.addLayout(row1)
        foot = QHBoxLayout()
        self.status = label("Select layers, then a button or right-click", "faint", wrap=True)
        foot.addWidget(self.status, 1)
        close = button("Close", primary=True)
        close.clicked.connect(self.accept)
        foot.addWidget(close)
        v.addLayout(foot)
        self.refresh()

    # ---------------------------------------------------------- the table
    def _docs(self):
        return [(s, self.host.annotation_doc(s)) for s in self.slides]

    def refresh(self):
        """Re-read every chosen slide's layers and rebuild the table, keeping the selection and the sort. New layers
        are saved first, so every layer has its ID."""
        if hasattr(self.host, "save_annotations"):
            self.host.save_annotations()
        lt = self.layer_table
        keep = {id(x[2]) for x in self.targets()}
        lt.setSortingEnabled(False)
        lt.blockSignals(True)
        lt.clear()
        n_layers = n_shapes = 0
        for s, doc in self._docs():
            mpp = doc.mpp or getattr(s, "mpp", None)
            for pos, lay in enumerate(doc.layers):
                area = doc.mm2(lay.area()) if (mpp and lay.annos) else None
                perim = lay.region().length * mpp / 1000 if (mpp and lay.annos) else None      # of the merged shapes
                it = _Item(lt, [s.name, str(lay.id) if lay.id is not None else "new", lay.name,
                                f"{len(lay.annos):,}", _area_text(area), _area_text(perim), ""])
                it.setData(C_SLIDE, REF, (s, doc, lay))
                it.setIcon(C_NAME, swatch_icon(lay.color, 12))
                it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
                it.setCheckState(C_SHOWN, Qt.Checked if lay.shown else Qt.Unchecked)
                it.setToolTip(C_SHOWN, "Shown on the slide (untick to hide; not an undo step)")
                for c, val in ((C_SLIDE, (s.name.casefold(), id(s), pos)), (C_ID, lay.id or 0),
                               (C_NAME, (_cf(lay.name), lay.id or 0)), (C_SHAPES, len(lay.annos)),
                               (C_AREA, area or 0.0), (C_PERIM, perim or 0.0), (C_SHOWN, int(lay.shown))):
                    it.setData(c, KEY, val)
                it.setToolTip(C_SLIDE, s.name)
                it.setToolTip(C_NAME, f"{lay.name} ({lay.color})" + ("" if lay.annos else "\nEmpty: no shapes"))
                for c in (C_SHAPES, C_AREA, C_PERIM):
                    it.setTextAlignment(c, Qt.AlignRight | Qt.AlignVCenter)
                if not lay.annos:
                    for c in range(len(HEADERS)):
                        it.setForeground(c, QColor(theme.TEXT_FAINT))
                it.setSelected(id(lay) in keep)
                n_layers += 1
                n_shapes += len(lay.annos)
        lt.setSortingEnabled(True)
        lt.blockSignals(False)
        n = len(self.slides)
        self.title.setText(f"{n_layers} layer{'s' if n_layers != 1 else ''} on {n} slide{'s' if n != 1 else ''}, "
                           f"{n_shapes:,} shapes")
        self._filter(self.search.text())
        self._sync_buttons()

    def _rows(self):
        lt = self.layer_table
        return [lt.topLevelItem(i) for i in range(lt.topLevelItemCount())]

    def _filter(self, text):
        """Layers whose name, or whose slide's name, has every word typed."""
        words = text.casefold().split()
        for it in self._rows():
            s, _doc, lay = it.data(C_SLIDE, REF)
            hay = f"{lay.name} {s.name}".casefold()
            it.setHidden(bool(words) and not all(w in hay for w in words))

    def _shown_ticked(self, item, column):
        if column != C_SHOWN:
            return
        s, doc, lay = item.data(C_SLIDE, REF)
        on = item.checkState(C_SHOWN) == Qt.Checked
        if lay.shown != on:
            lay.shown = on
            doc.changed(rebuild=False)
            QTimer.singleShot(0, self._after)            # not while the table is still sending this signal
            self.status.setText(f"{'Shown' if on else 'Hidden'}: '{lay.name}' on {s.name}.")

    # ---------------------------------------------------------- what is selected
    def targets(self):
        """The selected layers: [(slide, doc, layer)], in the table's order."""
        return [it.data(C_SLIDE, REF) for it in self._rows() if it.isSelected() and not it.isHidden()]

    def select_named(self, name):
        """Select every layer with this name (capitals ignored) on every slide."""
        want = _cf(name)
        self.layer_table.clearSelection()
        for it in self._rows():
            if _cf(it.data(C_SLIDE, REF)[2].name) == want and not it.isHidden():
                it.setSelected(True)

    def select_slide_layers(self, slides):
        """Select every layer of these slides."""
        want = {id(s) for s in slides}
        self.layer_table.clearSelection()
        for it in self._rows():
            if id(it.data(C_SLIDE, REF)[0]) in want and not it.isHidden():
                it.setSelected(True)

    @staticmethod
    def _by_doc(targets):
        by_doc = {}
        for s, doc, lay in targets:
            by_doc.setdefault(id(doc), (s, doc, []))[2].append(lay)
        return list(by_doc.values())

    def _sync_buttons(self):
        t = self.targets()
        has = bool(t)
        for b in (self.b_rename, self.b_colour, self.b_show, self.b_export, self.b_delete):
            b.setEnabled(has)
        self.b_merge.setEnabled(any(len(lays) >= 2 for _s, _d, lays in self._by_doc(t)))
        self.b_merge.setToolTip("Merge selected layers")
        self.b_copy.setEnabled(has and len({id(x[0]) for x in t}) == 1)
        self.b_copy.setToolTip("Copy to other slides"
                               if self.b_copy.isEnabled() or not has else
                               "Pick layers of one slide")

    # ---------------------------------------------------------- edits (one undo step per slide)
    def _edit(self, targets, label, fn):
        """Run fn(doc, [layers of that doc]) once per slide, each recorded as one undo step first."""
        groups = self._by_doc(targets)
        for s, doc, lays in groups:
            doc.record(label)
            fn(doc, lays)
            doc.active = max(0, min(doc.active, len(doc.layers) - 1))
            doc.changed()
        self._after()
        return len(groups)

    def _after(self):
        h = self.host
        act = getattr(h, "active", None)
        if act is not None and any(s is act for s in self.slides):
            h._show_doc(h.annotation_doc(act))
        self.changed.emit()
        self.refresh()

    def rename(self):
        """The selected layers all get the new name (each keeps its ID, shapes and color; nothing is combined)."""
        t = self.targets()
        if not t:
            return
        names = list(dict.fromkeys(x[2].name for x in t))
        new, ok = chrome.get_text(self, "Rename layers", f"New name for {len(t)} layer{'s' if len(t) != 1 else ''}"
                                       f" ({', '.join(names[:3])}{'…' if len(names) > 3 else ''}):", text=names[0])
        new = " ".join(new.split())
        if not ok or not new:
            return

        def fn(doc, lays):
            for l in lays:
                l.name = new
        n = self._edit(t, f"rename to '{new}'", fn)
        self.status.setText(f"Renamed {len(t)} layer{'s' if len(t) != 1 else ''} to '{new}' on {n} "
                            f"slide{'s' if n != 1 else ''}.")

    def merge(self):
        """On each slide, its selected layers become one: the first one (its ID, color), with all their shapes."""
        t = self.targets()
        groups = [g for g in self._by_doc(t) if len(g[2]) >= 2]
        if not groups:
            return
        names = list(dict.fromkeys(l.name for _s, _d, lays in groups for l in lays))
        new, ok = chrome.get_item(self, "Merge layers", "On each slide, merge the selected layers into one "
                                       "named:", names, 0, True)
        new = " ".join(str(new).split())
        if not ok or not new:
            return
        keep_targets = [(s, doc, l) for s, doc, lays in groups for l in lays]

        def fn(doc, lays):
            keep = lays[0]
            keep.name = new
            for o in lays[1:]:
                keep.annos.extend(o.annos)
                if o in doc.layers:
                    doc.layers.remove(o)
            keep.changed()
        n = self._edit(keep_targets, f"merge into '{new}'", fn)
        self.status.setText(f"Merged {len(keep_targets)} layers into one '{new}' layer on {n} "
                            f"slide{'s' if n != 1 else ''}.")

    def recolour(self):
        t = self.targets()
        if not t:
            return
        col = _pick_colour(self, t[0][2].color, "Layer color")
        if not col:
            return

        def fn(doc, lays):
            for l in lays:
                l.color = col
                l.version += 1
        n = self._edit(t, "change color", fn)
        self.status.setText(f"New color on {n} slide{'s' if n != 1 else ''}.")

    def toggle_shown(self):
        t = self.targets()
        if not t:
            return
        show = not all(l.shown for _s, _d, l in t)          # any hidden: show them all; else hide them all
        docs = {}
        for _s, doc, l in t:
            l.shown = show
            docs[id(doc)] = doc
        for doc in docs.values():
            doc.changed(rebuild=False)
        self._after()
        self.status.setText(f"{'Shown' if show else 'Hidden'} on {len(docs)} slide{'s' if len(docs) != 1 else ''} "
                            "(showing and hiding isn't an undo step).")

    def delete(self):
        t = self.targets()
        if not t:
            return
        shapes = sum(len(l.annos) for _s, _d, l in t)
        slides = len({id(x[0]) for x in t})
        names = list(dict.fromkeys(x[2].name for x in t))
        msg = (f"Delete {len(t)} layer{'s' if len(t) != 1 else ''} on {slides} slide{'s' if slides != 1 else ''}?"
               "\n\nCtrl+Z undoes it per slide.")
        if not chrome.ask(self, "Delete layers", msg, "Delete"):
            return

        def fn(doc, lays):
            for l in lays:
                if l in doc.layers:
                    doc.layers.remove(l)
        n = self._edit(t, "delete layers", fn)
        self.status.setText(f"Deleted {shapes:,} shapes on {n} slide{'s' if n != 1 else ''}.")

    def copy_to_slides(self, targets_slides=None):
        """Copy the selected layers (of one slide) onto other slides, each as a new layer there (same name, color
        and shapes; its own ID). `targets_slides`: for tests; else a slide picker."""
        t = self.targets()
        if not t or len({id(x[0]) for x in t}) != 1:
            return
        src, src_doc = t[0][0], t[0][1]
        if targets_slides is None:
            from .pickers import SlidePicker
            roots = self.host.library.roots if getattr(self.host, "library", None) is not None else []
            dlg = SlidePicker(roots, [], self)
            dlg.setWindowTitle(f"Copy to which slides? (from {src.name})")
            if dlg.exec() != QDialog.Accepted:
                return
            targets_slides = dlg.chosen()
        dests = [s for s in targets_slides if s is not src]
        if not dests:
            return
        size_differs, mapped = [], []
        mapper = getattr(self.host, "aligned_mapper", None)
        for d in dests:
            doc = self.host.annotation_doc(d)
            m = mapper(src, d) if mapper is not None else None      # aligned: the shapes land on the same tissue
            if m is not None:
                mapped.append(d.name)
            elif tuple(doc.size or (0, 0)) != tuple(src_doc.size or (0, 0)) and all(doc.size or (0, 0)):
                size_differs.append(d.name)
            doc.record(f"copy layers from {src.name}")
            for _s, _d, lay in t:
                dst = anno.Layer(lay.name, lay.color, lay.shown)
                doc.layers.append(dst)
                for a in lay.annos:
                    g = doc._clip(m(a.geom) if m is not None else a.geom)
                    if not g.is_empty:
                        kind = "polygon" if m is not None and a.kind in ("rectangle", "ellipse") else a.kind
                        dst.annos.append(anno.Annotation(g, kind))
                dst.changed()
            doc.changed()
        self._after()
        shapes = sum(len(l.annos) for _s, _d, l in t)
        warn = (f" Image size differs on {', '.join(size_differs[:3])}{'…' if len(size_differs) > 3 else ''}: "
                "check the shapes line up.") if size_differs else ""
        if mapped:
            warn = f" (through the alignment: {', '.join(mapped[:3])}{'…' if len(mapped) > 3 else ''})." + warn
        self.status.setText(f"Copied {len(t)} layer{'s' if len(t) != 1 else ''} to "
                            f"{len(dests)} slide{'s' if len(dests) != 1 else ''}{warn}")

    def export(self, folder=None):
        """GeoJSON per slide (only the selected layers) into a folder you choose; files named after the slides."""
        t = self.targets()
        if not t:
            return
        if folder is None:
            from . import dialogs
            folder = dialogs.pick_folder(self, "Export the selected layers to a folder", "annotations")
            if not folder:
                return
        by_doc = {}
        for s, doc, lay in t:
            if not self.host._slide_read(s) and Path(s.name).suffix.lower() not in (".svs", ".ndpi", ".tif", ".tiff"):
                s.open()                              # where its scanned area starts (MRXS, SCN) is in the slide's file
                if s.error:
                    self.status.setText(f"Can't export: {s.name} couldn't be read.")
                    return
                self.host.annotation_doc(s)
            by_doc.setdefault(id(doc), (s, doc, []))[2].append(lay)
        used, written, names = set(), [], set()
        for s, doc, lays in by_doc.values():
            stem = "".join(c if c not in '<>:"/\\|?*' else "_" for c in Path(s.name).stem) or "slide"
            name, k = stem, 2
            while name.casefold() in used:
                name, k = f"{stem} ({k})", k + 1
            used.add(name.casefold())
            Path(folder, name + ".geojson").write_text(json.dumps(doc.to_geojson(lays), separators=(",", ":")),
                                                      encoding="utf-8")
            written.append(Path(folder, name + ".geojson"))
            names.update(l.name for l in lays)
        exports.record("GeoJSON", "layers " + ", ".join(sorted(names)), written, [s.name for s, _d, _l in by_doc.values()])
        self.status.setText(f"Exported {len(by_doc)} GeoJSON file{'s' if len(by_doc) != 1 else ''} to {folder}.")

    # ---------------------------------------------------------- right-click
    def _context_menu(self, pos):
        lt = self.layer_table
        it = lt.itemAt(pos)
        if it is not None and not it.isSelected():
            lt.clearSelection()
            it.setSelected(True)
        t = self.targets()
        one_slide = len({id(x[0]) for x in t}) == 1
        s, _doc, lay = it.data(C_SLIDE, REF) if it is not None else (None, None, None)
        first = [(f"Select layers named '{lay.name}' on every slide", lambda: self.select_named(lay.name)),
                 (f"Select every layer of {s.name}", lambda: self.select_slide_layers([s])), None] if lay else []
        entries = first + [
                   ("Rename…", self.rename, bool(t)),
                   ("Merge into one…", self.merge, self.b_merge.isEnabled()),
                   ("Change color…", self.recolour, bool(t)),
                   ("Show / hide", self.toggle_shown, bool(t)),
                   None,
                   ("Copy to slides…", self.copy_to_slides, bool(t) and one_slide),
                   ("Export GeoJSON…", self.export, bool(t)),
                   None,
                   ("Delete…", self.delete, bool(t))]
        _menu(lt, entries, self.status.setText).exec(lt.viewport().mapToGlobal(pos))
