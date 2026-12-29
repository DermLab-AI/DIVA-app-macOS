"""The slide database (left panel): folders, the slide list with thumbnails, sorting, search, menus."""

from pathlib import Path

from PySide6.QtCore import QEvent, QItemSelectionModel, QPoint, QPointF, QRect, QRectF, QSize, QTimer, Qt, Signal
from PySide6.QtGui import QColor, QFont, QKeySequence, QPainter, QPainterPath, QPen, QShortcut
from PySide6.QtWidgets import (QApplication, QHBoxLayout, QHeaderView, QLineEdit, QListWidget, QListWidgetItem, QMenu,
                               QPushButton, QSplitter, QStyle, QStyledItemDelegate, QToolButton, QTreeWidget,
                               QTreeWidgetItem, QVBoxLayout, QWidget)

from . import chrome, icons, theme, widgets
from .branding import APP_NAME
from .widgets import FolderTree, _panel_header, label


# ================================================================ slide database (left)


class ThumbPeek(QWidget):
    """A bigger preview of a slide while the pointer rests on its thumbnail in the slide list: the whole
    slide in its real proportions (up to SIDE px on the long side), with its name and size underneath."""
    SIDE = 195                      # px on the long side

    def __init__(self):
        super().__init__(None, Qt.ToolTip | Qt.FramelessWindowHint | Qt.NoDropShadowWindowHint)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.image, self.caption, self.slide = None, "", None

    def show_for(self, slide, anchor_global, row_global_rect):
        img = getattr(slide, "thumb_image", None)
        if img is None or img.isNull():
            return False
        dpr = self.devicePixelRatioF() or 1.0
        k = min(self.SIDE / img.width(), self.SIDE / img.height())
        w, h = max(1, round(img.width() * k)), max(1, round(img.height() * k))
        self.image = img.scaled(round(w * dpr), round(h * dpr), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.image.setDevicePixelRatio(dpr)
        self.slide = slide
        size = f"{slide.width:,} × {slide.height:,} px" if getattr(slide, "width", 1) > 1 else ""
        self.caption = size
        self._img_size = QSize(w, h)
        self.resize(w + 16, h + 16 + (20 if size else 0))
        # beside the thumbnail, centered on its row, kept on the screen
        x, y = anchor_global.x() + 12, row_global_rect.center().y() - self.height() // 2
        scr = QApplication.screenAt(anchor_global)
        if scr is not None:
            g = scr.availableGeometry()
            x = min(x, g.right() - self.width() - 4)
            y = max(g.top() + 4, min(y, g.bottom() - self.height() - 4))
        self.move(x, y)
        self.show()
        self.update()
        return True

    def paintEvent(self, e):
        if self.image is None:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        p.setPen(QPen(QColor(theme.BORDER_STRONG), 1))
        p.setBrush(QColor(theme.BG_RAISED))
        p.drawRoundedRect(r, 8, 8)
        ir = QRectF(8, 8, self._img_size.width(), self._img_size.height())
        clip = QPainterPath()
        clip.addRoundedRect(ir, 4, 4)
        p.save()
        p.setClipPath(clip)
        p.drawImage(ir, self.image)
        p.restore()
        if self.caption:
            p.setFont(theme.font(10.5))
            p.setPen(QColor(theme.TEXT_DIM))
            p.drawText(QRectF(8, ir.bottom() + 2, ir.width(), 18), Qt.AlignLeft | Qt.AlignVCenter, self.caption)
        p.end()


class SlideDelegate(QStyledItemDelegate):
    """Compact slide row: small thumbnail and name; what the slide has is in its tooltip."""
    ROW_H = 48

    def sizeHint(self, option, index):
        return QSize(option.rect.width(), self.ROW_H)

    def paint(self, p, option, index):
        slide = index.data(Qt.UserRole)
        p.save()
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(option.rect).adjusted(6, 1, -6, -1)
        if option.state & QStyle.State_Selected:
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(theme.SELECTED))
            p.drawRoundedRect(r, 6, 6)
        elif option.state & QStyle.State_MouseOver:
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(theme.BG_HOVER))
            p.drawRoundedRect(r, 6, 6)

        thumb = slide.list_thumb()
        tr = self.thumb_rect(option.rect)
        clip = QPainterPath()
        clip.addRoundedRect(tr, 3, 3)
        p.save()
        p.setClipPath(clip)
        # the middle of the preview at the thumbnail's own shape (narrower than the preview: not squeezed)
        sw = min(thumb.width(), thumb.height() * tr.width() / tr.height())
        p.drawPixmap(tr, thumb, QRectF((thumb.width() - sw) / 2, 0, sw, thumb.height()))
        p.restore()
        p.setPen(QPen(QColor(theme.SHEEN), 1))
        p.setBrush(Qt.NoBrush)
        p.drawRoundedRect(tr, 3, 3)

        x = tr.right() + 10
        w = r.right() - 10 - x
        p.setFont(theme.font(12, QFont.Medium))
        p.setPen(QColor(theme.SELECTED_TEXT if option.state & QStyle.State_Selected else theme.TEXT))
        p.drawText(QRectF(x, r.top(), w, r.height()), Qt.AlignLeft | Qt.AlignVCenter,
                   p.fontMetrics().elidedText(slide.name, Qt.ElideMiddle, int(w)))
        p.restore()

    @staticmethod
    def thumb_rect(rect):
        """Where a row (its option.rect) draws the thumbnail."""
        r = QRectF(rect).adjusted(6, 1, -6, -1)
        return QRectF(r.left() + 8, r.center().y() - 14, 34, 28)

    _peek = None

    def helpEvent(self, event, view, option, index):
        slide = index.data(Qt.UserRole)
        from PySide6.QtWidgets import QToolTip
        tr = self.thumb_rect(option.rect)
        if tr.adjusted(-3, -3, 3, 3).contains(QPointF(event.pos())):     # on the thumbnail: the bigger preview
            if SlideDelegate._peek is None:
                SlideDelegate._peek = ThumbPeek()
            vp = view.viewport()
            anchor = vp.mapToGlobal(QPoint(int(tr.right()), int(tr.center().y())))
            row = QRect(vp.mapToGlobal(option.rect.topLeft()), option.rect.size())
            if SlideDelegate._peek.show_for(slide, anchor, row):
                QToolTip.hideText()
                self._peek_rect = tr.adjusted(-3, -3, 3, 3)
                self._watch(vp)
                return True
        n = self.annotation_count(slide)
        anno = f"{n:,} annotation{'s' if n != 1 else ''}" if n else "no annotations"
        sc = self.embedding_scales(slide)
        emb = "" if sc is None else (", embeddings at " + " and ".join(f"{m:g} µm/px" for m in sc)) if sc \
            else ", no embeddings"
        QToolTip.showText(event.globalPos(), f"{slide.name}\n{slide.stain}, {anno}{emb}", view)
        return True

    db = None                                          # the SlideDatabase (set when it makes this delegate)
    _peek_rect = None
    _watching = None

    def _watch(self, viewport):
        """Hide the preview when the pointer leaves the thumbnail (or the list), scrolls or clicks."""
        if self._watching is not viewport:
            viewport.installEventFilter(self)
            self._watching = viewport

    def eventFilter(self, obj, ev):
        peek = SlideDelegate._peek
        try:
            if peek is not None and peek.isVisible():
                t = ev.type()
                if t in (QEvent.Leave, QEvent.Wheel, QEvent.MouseButtonPress, QEvent.Hide) or (
                        t == QEvent.MouseMove and (self._peek_rect is None or
                                                   not self._peek_rect.contains(QPointF(ev.position())))):
                    peek.hide()
        except RuntimeError:                       # the app is closing: the preview is already gone
            SlideDelegate._peek = None
        return False

    def annotation_count(self, slide):
        f = getattr(self.db, "annotation_count", None)
        try:
            return int(f(slide)) if f else 0
        except Exception:
            return 0

    def embedding_scales(self, slide):
        f = getattr(self.db, "embedding_scales", None)
        try:
            return f(slide) if f else []
        except Exception:
            return []


# Sort orders for the slide library. Folders: by name or by when they were made / added. Slides: by
# name, or with annotations first (then by name).
FOLDER_SORTS = (("name", "Name (A to Z)"), ("name_desc", "Name (Z to A)"),
                ("newest", "Newest first"), ("oldest", "Oldest first"))


SLIDE_SORTS = (("name", "Name (A to Z)"), ("name_desc", "Name (Z to A)"),
               ("annotated", "With annotations first"))




def _natural(text):
    """Sort key for names: case-insensitive, numbers by value (Slide 2 before Slide 10)."""
    import re
    return [int(t) if t.isdigit() else t.casefold() for t in re.split(r"(\d+)", str(text))]


def _sort_setting(key, default, allowed):
    """A remembered sort order (not while tests run with their own data folder)."""
    import os
    if os.environ.get("DIVA_DATA"):
        return default
    from PySide6.QtCore import QSettings
    v = QSettings(APP_NAME, APP_NAME).value(f"library/{key}", default)
    return v if v in allowed else default


def _save_sort_setting(key, value):
    import os
    if os.environ.get("DIVA_DATA"):
        return
    from PySide6.QtCore import QSettings
    QSettings(APP_NAME, APP_NAME).setValue(f"library/{key}", value)


class SlideDatabase(QWidget):
    """Left panel: database folders (top) and the selected folders' slides (bottom)."""
    slideActivated = Signal(object)
    message = Signal(str)      # placeholder actions report here
    slidesRemoved = Signal(list)      # moved to the Trash or deleted: close their tabs
    locateSlide = Signal(object)      # a slide whose file is gone: show DIVA where it is now
    slidesDeleted = Signal(list)      # deleted for good (their annotations too)
    slidesCopied = Signal(list)       # [(copy, original)]: give each copy the original's annotations
    slideRenamed = Signal(object)
    manageAnnotations = Signal(list)  # slides: open the annotations manager for them
    analyze = Signal(list)            # slides: the Analyze window (everything that can be run on them)
    registrations = Signal(list)      # slides: the Registrations window (align them, what they are aligned with)
    alignOpen = Signal(object)        # a slide: open its newest alignment's slides side by side

    @property
    def _folder_icon(self):
        """The folder icon for new tree rows, in the current theme's colors."""
        if getattr(self, "_folder_icon_mode", None) != theme.MODE:
            self._folder_icon_made, self._folder_icon_mode = icons.icon("folder", 16), theme.MODE
        return self._folder_icon_made

    def __init__(self, database, folder_slides, library=None):
        super().__init__()
        self.setObjectName("sidePanel")
        self._database = database
        self._folder_slides = folder_slides
        self.library = library            # library.Library: folders and slides saved in the database
        # asks before something can't be undone (tests replace it): (title, text) -> True to go ahead
        self.record = lambda label, undo, redo: None      # the main window's undo history
        self.confirm = lambda title, text: chrome.ask(self, title, text, "Delete" if title.startswith("Delete") else "OK")
        self._nodes = {}                               # id(folder dict) -> the folder dict (see node())
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)

        split = QSplitter(Qt.Vertical)
        split.setObjectName("dbSplit")
        split.setHandleWidth(1)
        split.setChildrenCollapsible(False)

        # ---- top: folders
        top = QWidget()
        tv = QVBoxLayout(top)
        tv.setContentsMargins(0, 0, 0, 0)
        tv.setSpacing(0)
        head = _panel_header("DATABASE", button_icon="folder_plus", tip="New folder")
        head.button.clicked.connect(lambda: self.new_folder(self._single_folder()))
        self.folder_sort = _sort_setting("folder_sort", "name", [k for k, _ in FOLDER_SORTS])
        self.folder_sort_btn = self._sort_button(head, "Sort folders", FOLDER_SORTS, lambda: self.folder_sort,
                                                 self.set_folder_sort)
        tv.addWidget(head)
        tv.addSpacing(6)
        self.tree = FolderTree()
        self.tree.setObjectName("folders")
        self.tree.setSelectionMode(QTreeWidget.ExtendedSelection)
        self.tree.setEditTriggers(QTreeWidget.EditKeyPressed)
        self.tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._folder_menu)
        self.tree.setHeaderHidden(True)
        self.tree.setColumnCount(2)
        self.tree.setIndentation(14)
        self.tree.setIconSize(QSize(16, 16))
        self.tree.setAllColumnsShowFocus(True)
        self.tree.setMouseTracking(True)
        self.tree.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.tree.header().setStretchLastSection(False)
        self.tree.header().setSectionResizeMode(0, QHeaderView.Stretch)
        self.tree.header().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        tw = QHBoxLayout()
        tw.setContentsMargins(6, 0, 6, 8)
        tw.addWidget(self.tree)
        tv.addLayout(tw)
        for node in database:
            self._add_node(self.tree, node, self._folder_icon)
        self._trash_item = None
        if library is not None:              # the Trash: always last, can't be renamed or hold folders
            self._trash_item = self._add_node(self.tree, library.trash, icons.icon("trash", 16))
            self._trash_item.setFlags(self._trash_item.flags() & ~Qt.ItemIsEditable)
            self._trash_item.setToolTip(0, "Deleted slides\nRight-click: restore or delete for good")
        self.tree.expandAll()
        self._sort_tree()
        self.tree.slide_list = None                          # set below, once the list exists
        self.tree.on_slides_dropped = self._slides_dropped
        self.tree.setAcceptDrops(True)
        self.tree.viewport().setAcceptDrops(True)
        self.tree.setDropIndicatorShown(False)
        self.tree.itemSelectionChanged.connect(self._folders_changed)
        self.tree.itemChanged.connect(self._folder_renamed)
        split.addWidget(top)

        # ---- bottom: slides in the selected folder
        bottom = QWidget()
        bv = QVBoxLayout(bottom)
        bv.setContentsMargins(0, 0, 0, 0)
        bv.setSpacing(0)
        self.count = label("0", "badge")
        head = _panel_header("SLIDES", self.count, "plus", "Add slides…")
        head.button.clicked.connect(lambda: self.add_slides())
        self.slide_sort = _sort_setting("slide_sort", "name", [k for k, _ in SLIDE_SORTS])
        self.slide_sort_btn = self._sort_button(head, "Sort slides", SLIDE_SORTS, lambda: self.slide_sort,
                                                self.set_slide_sort)
        # how many annotations a slide has (MainWindow supplies it, from the annotation database)
        self.annotation_count = lambda slide: 0
        self.embedding_scales = lambda slide: []        # µm/px of the slide's embeddings (set by the main window)
        self.has_alignment = lambda slide: False         # the slide is in an alignment (set by the main window)
        self.can_link = lambda: False                    # side by side can be shown (GPU drawing; main window)
        self.busy_slides = lambda: set()                 # names of slides with a job running or queued
        self.label_entry = lambda sel: ("Set label…", None)    # main window: slide labels for `sel` (Explore)
        bv.addWidget(head)
        bv.addSpacing(8)
        # search: filters the selected folders' slides as you type (see _apply_search)
        self.search = search = QLineEdit()
        search.setObjectName("slideSearch")
        search.setPlaceholderText("Search slides")
        search.setToolTip("Search slides\nName, format, scanner or folder. Ctrl+F. Esc: clear")
        search.addAction(icons.icon("search", 16), QLineEdit.LeadingPosition)
        # clear button: the app's own thin x (Qt's default is a filled white circle), only while there is text
        self.search_clear = search.addAction(icons.icon("x", 14, theme.TEXT_FAINT, hover_color=theme.TEXT),
                                             QLineEdit.TrailingPosition)
        self.search_clear.setToolTip("Clear the search (Esc)")
        self.search_clear.triggered.connect(search.clear)
        self.search_clear.setVisible(False)
        search.textChanged.connect(lambda t: (self.search_clear.setVisible(bool(t)), self._apply_search()))
        search.returnPressed.connect(self._search_enter)
        QShortcut(QKeySequence(Qt.Key_Escape), search, activated=search.clear, context=Qt.WidgetShortcut)
        QShortcut(QKeySequence(Qt.Key_Down), search, activated=self._search_enter, context=Qt.WidgetShortcut)
        sw = QHBoxLayout()
        sw.setContentsMargins(10, 0, 10, 8)
        sw.addWidget(search)
        bv.addLayout(sw)
        # shown when nothing in the selected folders matches
        self.no_match = QWidget()
        nm = QVBoxLayout(self.no_match)
        nm.setContentsMargins(14, 2, 10, 8)
        nm.setSpacing(4)
        self.no_match_text = label("", "faint", wrap=True)
        nm.addWidget(self.no_match_text)
        self.search_all = QPushButton("Search all folders")
        self.search_all.setObjectName("ghost")
        self.search_all.setStyleSheet("padding: 2px 0px; text-align: left;")   # lines up with the text above
        self.search_all.setCursor(Qt.PointingHandCursor)
        self.search_all.clicked.connect(self._search_all_folders)
        nm.addWidget(self.search_all, 0, Qt.AlignLeft)
        self.no_match.hide()
        bv.addWidget(self.no_match)
        self.list = QListWidget()
        self.list.setItemDelegate(SlideDelegate(self.list))
        self.list.itemDelegate().db = self            # for each slide's annotation count
        self.list.setMouseTracking(True)
        self.list.setVerticalScrollMode(QListWidget.ScrollPerPixel)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.list.setStyleSheet("QListWidget::item, QListWidget::item:hover, QListWidget::item:selected { background: transparent; }")
        self.list.setSelectionMode(QListWidget.ExtendedSelection)
        self.list.itemDoubleClicked.connect(lambda it: self.slideActivated.emit(it.data(Qt.UserRole)))
        for key in (Qt.Key_Return, Qt.Key_Enter):              # Enter opens the selected slides
            QShortcut(QKeySequence(key), self.list, activated=lambda: [self.slideActivated.emit(sl)
                                                                       for sl in self.selected_slides()],
                      context=Qt.WidgetShortcut)
        self.list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self._slide_menu)
        # drag slides onto a folder to move them there (Ctrl: copy; onto the Trash: delete)
        self.list.setDragEnabled(True)
        self.list.setDragDropMode(QListWidget.DragOnly)
        self.list.setDefaultDropAction(Qt.CopyAction)
        self.tree.slide_list = self.list
        QShortcut(QKeySequence.Delete, self.list, activated=self._delete_key, context=Qt.WidgetShortcut)
        bv.addWidget(self.list, 1)
        from . import slides as wsi
        wsi.THUMBS.ready.connect(self._slide_details_ready)      # thumbnails arrive in the background
        split.addWidget(bottom)
        split.setSizes([300, 520])
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        v.addWidget(split)

    def node(self, item):
        """The folder (a dict in the database list) a tree row stands for, itself rather than a copy."""
        return self._nodes.get(item.data(0, Qt.UserRole)) if item is not None else None

    def _add_node(self, parent, node, icon):
        it = QTreeWidgetItem(parent, [node["name"], str(len(self._folder_slides(node)))])
        it.setIcon(0, icon)
        self._nodes[id(node)] = node                # Qt would hand back a copy of the dict: keep a key
        it.setData(0, Qt.UserRole, id(node))
        it.setFlags(it.flags() | Qt.ItemIsEditable)
        it.setForeground(1, QColor(theme.TEXT_FAINT))
        it.setTextAlignment(1, Qt.AlignRight | Qt.AlignVCenter)
        it.setToolTip(0, node["name"])
        for child in node.get("children", []):
            self._add_node(it, child, icon)
        return it

    # ---- folders
    def selected_folders(self):
        """Selected folders in tree order, without folders already inside another selected one."""
        items = [it for it in self.tree.selectedItems()]
        chosen = []
        for it in items:
            p = it.parent()
            while p is not None and p not in items:
                p = p.parent()
            if p is None:
                chosen.append(it)
        return chosen

    def _single_folder(self):
        sel = self.tree.selectedItems()
        return sel[0] if len(sel) == 1 else None

    def _slide_details_ready(self, _slide):
        """A slide's file has been read in the background (thumbnail, scanner): redraw, and search again
        if a search is on (it may match the scanner name now)."""
        self.list.viewport().update()
        if self.search.text().strip():
            self._apply_search()

    # ---- sorting
    def _sort_button(self, head, tip, options, current, choose):
        """A sort button in a panel header, left of its other button: a menu of sort orders."""
        b = QToolButton()
        b.setObjectName("iconButton")
        b.setIcon(icons.icon("sort", 16))

        def make_menu():
            m = QMenu(b)
            m.addSection(tip)
            for key, text in options:
                a = m.addAction(text, lambda k=key: choose(k))
                a.setCheckable(True)
                a.setChecked(key == current())
            return m

        b.make_menu = make_menu
        b.clicked.connect(lambda: make_menu().exec(b.mapToGlobal(QPoint(0, b.height()))))
        b._tip = tip
        lay = head.layout()
        lay.insertWidget(lay.count() - 1 if head.button is not None else lay.count(), b)
        b.setToolTip(f"{tip}: {dict(options)[current()]}")
        return b

    def set_folder_sort(self, key):
        """Order the folders (and the subfolders in each) by name or by date."""
        self.folder_sort = key
        _save_sort_setting("folder_sort", key)
        self.folder_sort_btn.setToolTip(f"Sort folders: {dict(FOLDER_SORTS)[key]}")
        self._sort_tree()

    def set_slide_sort(self, key):
        """Order the slide list: by name, or slides with annotations / analysis results first."""
        self.slide_sort = key
        _save_sort_setting("slide_sort", key)
        self.slide_sort_btn.setToolTip(f"Sort slides: {dict(SLIDE_SORTS)[key]}")
        self._folders_changed()

    def _folder_key(self, item):
        node = self.node(item) or {}
        if self.folder_sort in ("newest", "oldest"):
            t = node.get("added", 0.0)
            return (-t if self.folder_sort == "newest" else t, _natural(item.text(0)))
        return _natural(item.text(0))

    def _sort_tree(self):
        """Reorder every level of the folder tree, keeping what is selected, expanded and current."""
        t = self.tree
        selected = {id(self.node(it)) for it in t.selectedItems()}
        current = self.node(t.currentItem()) if t.currentItem() is not None else None
        expanded = set()

        def note(it):
            if it.isExpanded():
                expanded.add(id(self.node(it)))
            for i in range(it.childCount()):
                note(it.child(i))

        for i in range(t.topLevelItemCount()):
            note(t.topLevelItem(i))
        rev = self.folder_sort == "name_desc"

        def order(items):
            return sorted(items, key=self._folder_key, reverse=rev)

        t.blockSignals(True)
        taken = [t.takeTopLevelItem(0) for _ in range(t.topLevelItemCount())]
        trash = [it for it in taken if (self.node(it) or {}).get("trash")]
        tops = order([it for it in taken if it not in trash]) + trash        # the Trash stays last
        t.addTopLevelItems(tops)

        def fix(it):
            kids = order(it.takeChildren())
            it.addChildren(kids)
            it.setExpanded(id(self.node(it)) in expanded)
            for k in kids:
                fix(k)
            it.setSelected(id(self.node(it)) in selected)

        for it in tops:
            fix(it)
        if current is not None:
            hit = self._item_for(current)
            if hit is not None:
                t.setCurrentItem(hit, 0, QItemSelectionModel.NoUpdate)
        t.blockSignals(False)
        t.viewport().update()

    def _item_for(self, node):
        def walk(it):
            if self.node(it) is node:
                return it
            for i in range(it.childCount()):
                hit = walk(it.child(i))
                if hit is not None:
                    return hit
            return None
        for i in range(self.tree.topLevelItemCount()):
            hit = walk(self.tree.topLevelItem(i))
            if hit is not None:
                return hit
        return None

    def _sorted_slides(self, pairs):
        """[(slide, folders)] in the slide sort order (ties by name)."""
        mode = self.slide_sort
        name = lambda sl: _natural(getattr(sl, "name", ""))      # noqa: E731
        if mode == "name_desc":
            return sorted(pairs, key=lambda t: name(t[0]), reverse=True)
        if mode == "annotated":
            counts = {id(sl): self.annotation_count(sl) for sl, _ in pairs}
            return sorted(pairs, key=lambda t: (counts[id(t[0])] == 0, name(t[0])))
        return sorted(pairs, key=lambda t: name(t[0]))

    def _with_folders(self, node, path=()):
        """[(slide, folder names from the top down)] for a folder and its subfolders."""
        path = path + (node["name"],)
        out = [(sl, path) for sl in node.get("slides", [])]
        for child in node.get("children", []):
            out.extend(self._with_folders(child, path))
        return out

    @staticmethod
    def _search_text(slide, folders):
        """What the search looks in: name, format, scanner or stain, status, and the folders it is in."""
        parts = [getattr(slide, "name", ""), getattr(slide, "format", ""), getattr(slide, "stain", ""),
                 getattr(slide, "status", ""), *folders]
        return " ".join(str(x) for x in parts if x).casefold()

    @staticmethod
    def _matches(text, words):
        return all(w in text for w in words)

    def _query(self):
        return self.search.text().casefold().split()

    def _folders_changed(self):
        self.list.clear()
        items = self.selected_folders()
        seen, pairs = set(), []
        for it in items:
            node = self.node(it)
            parent, path = it.parent(), ()
            while parent is not None:                     # the folders above, for searching by folder name
                path = (parent.text(0),) + path
                parent = parent.parent()
            for sl, folders in self._with_folders(node, path):
                if id(sl) not in seen:
                    seen.add(id(sl))
                    pairs.append((sl, folders))
        for sl, folders in self._sorted_slides(pairs):
            li = QListWidgetItem()
            li.setData(Qt.UserRole, sl)
            li.setData(Qt.UserRole + 1, folders)          # searched with the slide's details (see _apply_search)
            self.list.addItem(li)
        self._apply_search()

    def _apply_search(self):
        """Show only the slides matching every word typed (anywhere in name, format, scanner or folder)."""
        words = self._query()
        total = self.list.count()
        shown = 0
        for i in range(total):
            li = self.list.item(i)
            # worked out now, not when listed: a slide's scanner is known only once its file has been read
            hit = not words or self._matches(self._search_text(li.data(Qt.UserRole), li.data(Qt.UserRole + 1) or ()), words)
            li.setHidden(not hit)
            if not hit and li.isSelected():
                li.setSelected(False)
            shown += hit
        self.count.setText(str(total) if not words else f"{shown} of {total}")
        if words and shown == 0:
            elsewhere = self._matches_elsewhere(words)
            q = self.search.text().strip()
            where = "the selected folders" if len(self.selected_folders()) > 1 else "this folder"
            self.no_match_text.setText(f"No slides in {where} match \u201c{q}\u201d." +
                                       (f" {elsewhere} in other folders." if elsewhere else ""))
            self.search_all.setVisible(elsewhere > 0)
            self.no_match.show()
        else:
            self.no_match.hide()

    def _matches_elsewhere(self, words):
        """How many slides in the whole database match (counted once each)."""
        seen = set()
        for node in self._database:
            for sl, folders in self._with_folders(node):
                if id(sl) not in seen and self._matches(self._search_text(sl, folders), words):
                    seen.add(id(sl))
        return len(seen)

    def _search_all_folders(self):
        """Select every top-level folder, keeping the search, so matches anywhere show."""
        self.tree.blockSignals(True)
        self.tree.clearSelection()
        for i in range(self.tree.topLevelItemCount()):
            self.tree.topLevelItem(i).setSelected(True)
        self.tree.blockSignals(False)
        self._folders_changed()

    def _search_enter(self):
        """Enter or Down in the search box: go to the first match (Enter there opens it)."""
        first = next((self.list.item(i) for i in range(self.list.count()) if not self.list.item(i).isHidden()), None)
        if first is None:
            return
        self.list.clearSelection()
        self.list.setCurrentItem(first)
        first.setSelected(True)
        self.list.setFocus()

    def focus_search(self):
        """Ctrl+F: put the cursor in the search box, its text selected."""
        self.search.setFocus()
        self.search.selectAll()

    def clear_search(self):
        if self.search.text():
            self.search.clear()

    def visible_slides(self):
        """The slides the list shows now (the selected folders', minus those the search hides)."""
        return [self.list.item(i).data(Qt.UserRole) for i in range(self.list.count())
                if not self.list.item(i).isHidden()]

    def new_folder(self, parent_item=None):
        """Add a folder (inside `parent_item`, or at the top level) and start renaming it."""
        siblings = ([parent_item.child(i).text(0) for i in range(parent_item.childCount())] if parent_item
                    else [self.tree.topLevelItem(i).text(0) for i in range(self.tree.topLevelItemCount())])
        name, n = "New folder", 2
        while name in siblings:
            name, n = f"New folder {n}", n + 1
        if parent_item is not None and parent_item is self._trash_item:
            parent_item = None                                   # no folders in the Trash
        if self.library is not None:
            node = self.library.new_folder(self.node(parent_item) if parent_item else None, name)
            if parent_item:
                parent_item.setExpanded(True)
        else:
            import time
            node = {"name": name, "slides": [], "children": [], "added": time.time()}
            if parent_item:
                self.node(parent_item).setdefault("children", []).append(node)
                parent_item.setExpanded(True)
            else:
                self._database.append(node)
        self.tree.blockSignals(True)
        it = self._add_node(parent_item or self.tree, node, self._folder_icon)
        self.tree.blockSignals(False)
        self.tree.clearSelection()
        self.tree.setCurrentItem(it)
        self.tree.scrollToItem(it)
        self.tree.editItem(it, 0)
        return it

    def _folder_renamed(self, item, column):
        if column != 0:
            return
        node = self.node(item)
        name = item.text(0).strip()
        if not name:                       # empty name: put the old one back
            self.tree.blockSignals(True)
            item.setText(0, node["name"])
            self.tree.blockSignals(False)
            return
        if node is None or node.get("trash"):            # a row being built (icon set before its folder)
            return
        if self.library is not None and node.get("id") is not None:
            if name != node["name"]:
                old = node["name"]
                self.library.rename_folder(node, name)
                self.record("rename folder", lambda: self._rename_folder(node, old),
                            lambda: self._rename_folder(node, name))
        else:
            node["name"] = name
        self.tree.blockSignals(True)
        item.setToolTip(0, name)
        self.tree.blockSignals(False)
        QTimer.singleShot(0, self._sort_tree)     # after the editor closes: the renamed folder takes its place
        self._folders_changed()

    def _rename_folder(self, node, name):
        self.library.rename_folder(node, name)
        it = self._item_for(node)
        if it is not None:
            self.tree.blockSignals(True)
            it.setText(0, name)
            it.setToolTip(0, name)
            self.tree.blockSignals(False)
        self._sort_tree()
        self._folders_changed()

    def _choose_duplicate_imports(self, paths):
        """Resolve already registered sources before adding files from the picker."""
        from . import slides as wsi
        from .tissue_model import source_image

        existing = {}
        slides = self.library.all_slides()              # not the Trash: a file from there comes in as new
        for slide in sorted(slides, key=lambda s: (s.copy_of is not None, s.lib_id)):
            existing.setdefault(source_image(slide), slide)
        new, duplicates = [], []
        for path in paths:
            match = existing.get(source_image(wsi.RealSlide(path)))
            if match is None:
                new.append(path)
            else:
                duplicates.append((path, match))
        if not duplicates:
            return paths, [], False
        options = ["Open existing", "Create separate copies", "Skip duplicates"]
        action, ok = chrome.get_item(
            self, "Slides already in the library",
            f"{len(duplicates)} selected file{'s are' if len(duplicates) != 1 else ' is'} already in DIVA.",
            options)
        if not ok:
            return [], [], False
        if action == "Create separate copies":
            return paths, [], True
        if action == "Open existing":
            return new, list(dict.fromkeys(slide for _, slide in duplicates)), False
        return new, [], False

    def add_slides(self, folder_item=None, paths=None):
        """Add slide files to a folder (the selected one, or a new 'Imported slides' folder).
        Files OpenSlide can't read are skipped and reported."""
        from . import slides as wsi
        if not wsi.available():
            self.message.emit("Reading slide files needs OpenSlide: pip install openslide-bin openslide-python")
            return []
        interactive = paths is None
        if interactive:
            from . import dialogs
            exts = " ".join(f"*{e}" for e in wsi.SLIDE_EXTENSIONS)
            paths = dialogs.open_files(self, "Add slides", "slides", f"Slide files ({exts});;All files (*)")
        if not paths:
            return []
        to_open, make_copies = [], False
        if interactive and self.library is not None:
            paths, to_open, make_copies = self._choose_duplicate_imports(paths)
        if not paths:
            for slide in to_open:
                self.slideActivated.emit(slide)
            return []
        folder_item = folder_item or self._single_folder()
        if folder_item is self._trash_item:
            folder_item = None
        if folder_item is None:
            folder_item = next((self.tree.topLevelItem(i) for i in range(self.tree.topLevelItemCount())
                                if self.tree.topLevelItem(i).text(0) == "Imported slides"), None)
            if folder_item is None:
                import time
                if self.library is not None:
                    node = self.library.new_folder(None, "Imported slides")
                else:
                    node = {"name": "Imported slides", "slides": [], "children": [], "added": time.time()}
                    self._database.append(node)
                folder_item = self._add_node(self.tree, node, self._folder_icon)
                self._sort_tree()
        node = self.node(folder_item)
        if self.library is not None:
            added, copies, skipped = self.library.add_files(node, paths, copy_here=make_copies)
            if copies:
                self.slidesCopied.emit(copies)
            self._refresh_counts()
            self.tree.clearSelection()
            self.tree.setCurrentItem(folder_item)
            self._folders_changed()
            msg = f"Added {len(added)} slide{'s' if len(added) != 1 else ''} to {node['name']}"
            if copies:
                msg += f"; {len(copies)} already in the library came in as copies (own annotations)"
            if skipped:
                msg += f"; skipped {len(skipped)} file{'s' if len(skipped) != 1 else ''} that aren't slides"
            self.message.emit(msg)
            for slide in to_open:
                self.slideActivated.emit(slide)
            return added + [c for c, _o in copies]
        have = {str(getattr(s, "path", "")) for s in self._folder_slides(node)}
        added, skipped = [], []
        for p in paths:
            s = wsi.RealSlide(p)                     # a .dcm file stands for its whole DICOM folder
            if str(s.path) in have:
                continue
            have.add(str(s.path))
            (added if wsi.is_slide_file(s.path) else skipped).append(s)
        node.setdefault("slides", []).extend(added)
        self._refresh_counts()
        self.tree.clearSelection()
        self.tree.setCurrentItem(folder_item)
        self._folders_changed()
        msg = f"Added {len(added)} slide{'s' if len(added) != 1 else ''} to {node['name']}"
        if skipped:
            msg += f"; skipped {len(skipped)} file{'s' if len(skipped) != 1 else ''} that aren't slides"
        self.message.emit(msg)
        return added

    def _refresh_counts(self):
        def walk(item):
            item.setText(1, str(len(self._folder_slides(self.node(item)))))
            for i in range(item.childCount()):
                walk(item.child(i))
        self.tree.blockSignals(True)
        for i in range(self.tree.topLevelItemCount()):
            walk(self.tree.topLevelItem(i))
        self.tree.blockSignals(False)

    def _open_folder_slides(self):
        for sl in self.visible_slides():
            self.slideActivated.emit(sl)

    def _folder_menu(self, pos):
        it = self.tree.itemAt(pos)
        if it is not None and not it.isSelected():
            self.tree.clearSelection()
            self.tree.setCurrentItem(it)
        sel = self.selected_folders()
        one = len(sel) == 1
        say = self.message.emit
        if self._trash_item is not None and self._trash_item in sel:
            n = len(self.library.trash["slides"])
            entries = [("Restore all", lambda: self.restore_slides(list(self.library.trash["slides"])), n > 0),
                       None,
                       (f"Empty Trash ({n} slide{'s' if n != 1 else ''})…", self.empty_trash, n > 0)]
            widgets._menu(self.tree, entries, say).exec(self.tree.viewport().mapToGlobal(pos))
            return
        if not sel:
            entries = [("New folder", lambda: self.new_folder()), None,
                       ("Expand all", self.tree.expandAll), ("Collapse all", self.tree.collapseAll)]
        else:
            n = len(self.visible_slides())
            entries = [
                ("New subfolder", lambda: self.new_folder(sel[0]), one),
                ("Rename", lambda: self.tree.editItem(sel[0], 0), one),
                None,
                ("Add slides…", lambda: self.add_slides(sel[0]), one),
                (f"Open all {n} slides" if n != 1 else "Open slide", self._open_folder_slides, n > 0),
                (f"Manage annotations of {n} slides…" if n != 1 else "Manage annotations…",
                 lambda: self.manageAnnotations.emit(list(self.visible_slides())), n > 0),
                None,
                (f"Analyze {n} slides…" if n != 1 else "Analyze…",
                 lambda: self.analyze.emit(list(self.visible_slides())), n > 0),
                None,
                ("Expand all", self.tree.expandAll),
                ("Collapse all", self.tree.collapseAll),
                ("Delete folder…" if one else f"Delete {len(sel)} folders…",
                 (lambda: self.delete_folders(sel)) if self.library is not None else None),
            ]
        widgets._menu(self.tree, entries, say).exec(self.tree.viewport().mapToGlobal(pos))

    # ---- slides
    def selected_slides(self):
        return [self.list.item(i).data(Qt.UserRole) for i in range(self.list.count())
                if self.list.item(i).isSelected() and not self.list.item(i).isHidden()]

    def _slide_menu(self, pos):
        it = self.list.itemAt(pos)
        if it is None:
            return
        if not it.isSelected():
            self.list.clearSelection()
            it.setSelected(True)
        sel = self.selected_slides()
        one = len(sel) == 1
        say = self.message.emit
        if self._viewing_trash():
            n = len(sel)
            entries = [("Restore" if n == 1 else f"Restore {n} slides", lambda: self.restore_slides(sel)),
                       None,
                       ("Delete permanently…\tDel", lambda: self.delete_slides(sel))]
            widgets._menu(self.list, entries, say).exec(self.list.viewport().mapToGlobal(pos))
            return
        lib = self.library

        def folder_entries(action):
            out = []

            def walk(nodes, depth=0):
                for nd in sorted(nodes, key=lambda x: _natural(x["name"])):
                    out.append(("    " * depth + nd["name"], (lambda n=nd: action(sel, n)) if lib else None))
                    walk(nd.get("children", []), depth + 1)
            walk(self._database)
            return out

        missing = one and lib is not None and not Path(sel[0].path).exists()
        entries = [
            ("Open" if one else f"Open {len(sel)} slides", lambda: [self.slideActivated.emit(s) for s in sel]),
            *([("Locate file…", lambda: self.locateSlide.emit(sel[0]))] if missing else []),
            None,
            ("Analyze…" if one else f"Analyze {len(sel)} slides…", lambda: self.analyze.emit(list(sel))),
            self.label_entry(sel),
            None,
            ("Registrations…", lambda: self.registrations.emit(list(sel))),
            ("Open registered slides", lambda: self.alignOpen.emit(sel[0]),
             one and self.has_alignment(sel[0]) and self.can_link()),
            None,
            ("Move to folder", folder_entries(self.move_slides)),
            ("Copy to folder", folder_entries(self.copy_slides)),
            ("Copy path", lambda: self._copy_paths(sel)),
            ("Show in Explorer", lambda: self._show_in_explorer(sel[0]), one),
            ("Rename…", (lambda: self.rename_slide(sel[0])) if lib else None, one),
            None,
            ("Manage annotations…", lambda: self.manageAnnotations.emit(list(sel))),
            None,
            ("Move to Trash\tDel" if one else f"Move {len(sel)} slides to Trash\tDel",
             (lambda: self.trash_slides(sel)) if lib else None),
        ]
        widgets._menu(self.list, entries, say).exec(self.list.viewport().mapToGlobal(pos))

    # ---- library operations (folders and slides saved in the database; see library.py)
    def _viewing_trash(self):
        return self._trash_item is not None and self._trash_item in self.selected_folders()

    def _after_change(self):
        """Counts, the Trash's count and the slide list, after the library changed."""
        self._refresh_counts()
        self._folders_changed()

    def _delete_key(self):
        sel = self.selected_slides()
        if not sel or self.library is None:
            return
        if self._viewing_trash():
            self.delete_slides(sel)
        else:
            self.trash_slides(sel)

    def trash_slides(self, slides):
        """Move slides to the Trash (Delete key, menu, or dropping them on the Trash)."""
        slides = [s for s in slides if not getattr(s, "trashed", None)]
        if not slides:
            return
        self._trash(slides)
        n = len(slides)
        self.record(f"move {n} slide{'s' if n != 1 else ''} to Trash", lambda: self._restore(slides),
                    lambda: self._trash(slides))
        self.message.emit(f"Moved {n} slide{'s' if n != 1 else ''} to Trash (Ctrl+Z to undo)")

    def _trash(self, slides):
        slides = [s for s in slides if not getattr(s, "trashed", None) and not getattr(s, "lib_deleted", False)]
        self.library.trash_slides(slides)
        self.slidesRemoved.emit(slides)
        self._after_change()

    def _restore(self, slides):
        slides = [s for s in slides if getattr(s, "trashed", None) and not getattr(s, "lib_deleted", False)]
        before = len(self._database)
        self.library.restore_slides(slides)
        if len(self._database) != before:              # "Restored slides" was made for slides whose folder is gone
            self._add_node(self.tree, self._database[-1], self._folder_icon)
            self._sort_tree()
        self._after_change()

    def restore_slides(self, slides):
        slides = [s for s in slides if getattr(s, "trashed", None)]
        if not slides:
            return
        self._restore(slides)
        n = len(slides)
        self.record(f"restore {n} slide{'s' if n != 1 else ''}", lambda: self._trash(slides),
                    lambda: self._restore(slides))
        self.message.emit(f"Restored {n} slide{'s' if n != 1 else ''}")

    def delete_slides(self, slides):
        """Delete slides for good (from the Trash), with their annotations, after asking."""
        if not slides:
            return False
        n = len(slides)
        what = f"'{slides[0].name}'" if n == 1 else f"{n} slides"
        busy = self.busy_slides() & {s.name for s in slides}
        if busy:
            self.message.emit(f"Can't delete {sorted(busy)[0]} yet: a job is using it. Cancel the job or let it finish")
            return False
        them = "it" if n == 1 else "them"
        if not self.confirm("Delete permanently",
                            f"Delete {what} permanently?\n\nThis removes {them} from DIVA with all annotations, cells, "
                            f"results, labels and alignments. It can't be undone.\n\nThe image "
                            f"file{'s stay' if n != 1 else ' stays'} on your disk."):
            return False
        self.library.delete_slides(slides)
        self.slidesRemoved.emit(slides)
        self.slidesDeleted.emit(slides)
        self._after_change()
        self.message.emit(f"Deleted {what} for good")
        return True

    def empty_trash(self):
        return self.delete_slides(list(self.library.trash["slides"]))

    def delete_folders(self, items):
        """Delete folders (and their subfolders) at once; their slides go to the Trash."""
        items = [it for it in items if it is not self._trash_item]
        if not items:
            return False
        nodes = [self.node(it) for it in items]
        n_slides = sum(len(self._folder_slides(nd)) for nd in nodes)
        names = f"'{nodes[0]['name']}'" if len(nodes) == 1 else f"{len(nodes)} folders"
        subs = any(nd["children"] for nd in nodes)
        if not self.confirm("Delete folder", f"Delete {names}{' and its subfolders' if subs else ''}?\n\n"
                            f"{'Its' if len(nodes) == 1 else 'Their'} {n_slides} slide{'s' if n_slides != 1 else ''} "
                            "go to the Trash, where you can restore them."):
            return False
        kept = []
        for nd in nodes:
            contents, todo = [], [nd]
            while todo:
                x = todo.pop(0)
                contents.append((x, list(x["slides"])))
                todo += x["children"]
            kept.append((nd, contents))
        self._delete_folders(nodes)

        def undo():
            for nd, contents in kept:
                self.library.undelete_folder(nd, contents)
                up = self.library._folder_by_id.get(nd.get("parent"))
                self._add_node(self._item_for(up) or self.tree, nd, self._folder_icon)
            self._sort_tree()
            self._after_change()
        self.record(f"delete {names}", undo, lambda: self._delete_folders(nodes))
        self.message.emit(f"Deleted {names}; {n_slides} slide{'s' if n_slides != 1 else ''} moved to the Trash "
                          "(Ctrl+Z to undo)")
        return True

    def _item_for(self, node):
        """The tree row of a folder, or None."""
        def walk(it):
            if node is not None and self.node(it) is node:
                return it
            for i in range(it.childCount()):
                got = walk(it.child(i))
                if got is not None:
                    return got
            return None
        return walk(self.tree.invisibleRootItem()) if node is not None else None

    def _delete_folders(self, nodes):
        trashed = []
        for nd in nodes:
            it = self._item_for(nd)
            trashed += self.library.delete_folder(nd)
            if it is not None:
                (it.parent() or self.tree.invisibleRootItem()).removeChild(it)
        self.slidesRemoved.emit(trashed)
        self.tree.clearSelection()
        self._after_change()

    def move_slides(self, slides, node):
        if node.get("trash"):
            return self.trash_slides(slides)
        before = {id(s): self.library.folder_of(s) for s in slides}
        moved = self.library.move_slides(slides, node)
        self._after_change()
        if moved:
            was = [(s, before[id(s)]) for s in moved if before[id(s)] is not None]

            def undo():
                for s, old in was:
                    if not getattr(s, "lib_deleted", False) and self.library._folder_by_id.get(old["id"]) is old:
                        self.library.move_slides([s], old)
                self._after_change()

            def redo():
                self.library.move_slides([s for s, _o in was if not getattr(s, "lib_deleted", False)], node)
                self._after_change()
            self.record(f"move {len(moved)} slide{'s' if len(moved) != 1 else ''} to {node['name']}", undo, redo)
            self.message.emit(f"Moved {len(moved)} slide{'s' if len(moved) != 1 else ''} to {node['name']}")
        return moved

    def copy_slides(self, slides, node):
        """Copies of the slides in `node`, named '... (copy)', each with its own annotations (a copy of the
        original's)."""
        if node.get("trash") or not slides:
            return []
        copies = self.library.copy_slides(slides, node)
        self.slidesCopied.emit(list(zip(copies, slides)))
        self._after_change()
        self.message.emit(f"Copied {len(copies)} slide{'s' if len(copies) != 1 else ''} to {node['name']}")
        return copies

    def _slides_dropped(self, item, copy):
        """Slides dragged from the list onto a folder: move them there (Ctrl: copy); onto the Trash: delete."""
        sel = self.selected_slides()
        node = self.node(item)
        if not sel or node is None or self.library is None:
            return
        if node.get("trash"):
            if not self._viewing_trash():
                self.trash_slides(sel)
            return
        if self._viewing_trash():
            self.restore_slides(sel)                      # out of the Trash, into the folder it was dropped on
            self.move_slides(sel, node)
            return
        (self.copy_slides if copy else self.move_slides)(sel, node)

    def rename_slide(self, slide, name=None):
        if name is None:
            name, ok = chrome.get_text(self, "Rename slide", "Name in the library (the file keeps its name):",
                                            text=slide.name)
            if not ok:
                return
        name = (name or "").strip()
        if name and name != slide.name:
            old = slide.name
            self._rename_slide(slide, name)
            self.record("rename slide", lambda: self._rename_slide(slide, old), lambda: self._rename_slide(slide, name))

    def _rename_slide(self, slide, name):
        if getattr(slide, "lib_deleted", False):
            return
        self.library.rename_slide(slide, name)
        self.slideRenamed.emit(slide)
        self._folders_changed()

    def _copy_paths(self, slides):
        from PySide6.QtWidgets import QApplication
        QApplication.clipboard().setText("\n".join(str(s.path) for s in slides))
        self.message.emit("Copied the file path" + ("s" if len(slides) > 1 else ""))

    def _show_in_explorer(self, slide):
        import subprocess
        import sys
        p = Path(slide.path)
        if not p.exists():
            self.message.emit(f"Can't find {p}")
            return
        if sys.platform == "win32":
            subprocess.Popen(["explorer", "/select,", str(p)])
        else:
            from PySide6.QtCore import QUrl
            from PySide6.QtGui import QDesktopServices
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(p.parent)))

    def select_folder(self, path):
        """Select a folder by its path of names, e.g. ["CD8 immunotherapy cohort", "Responders"]."""
        items = [self.tree.topLevelItem(i) for i in range(self.tree.topLevelItemCount())]
        item = None
        for name in path:
            item = next(it for it in items if it.text(0) == name)
            items = [item.child(i) for i in range(item.childCount())]
        self.tree.clearSelection()
        self.tree.setCurrentItem(item)

    def mark_open(self, slide):
        """Highlight the open slide in the list (or nothing when no slide is open).
        A multi-selection that already includes the slide is left alone."""
        if slide is not None and slide in self.selected_slides():
            return
        self.list.clearSelection()
        for i in range(self.list.count()):
            if self.list.item(i).data(Qt.UserRole) is slide and not self.list.item(i).isHidden():
                self.list.setCurrentRow(i)
                return
        self.list.setCurrentRow(-1)
