"""The Explore tab: everything done with embeddings (what the AI backbone sees in every patch of tissue). The
embeddings are made at the top; the analyses below use them, one section open at a time. Every section starts
folded; above them the LLM assistant, a chat about DIVA (assistant.py)."""

from PySide6.QtCore import QTimer, Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QHeaderView, QProgressBar, QSizePolicy,
                               QSlider, QTreeWidget, QTreeWidgetItem)

from . import sessionlog, theme
from .pickers import SlidePicker
from .widgets import (FoldSection, Page, Section, _slim_combo, button, data_table, form_row, label, row,
                      swatch_icon)


def _table(headers, stretch=0):
    """A small data table for a section (the one table look)."""
    t = data_table(QTreeWidget())
    t.setHeaderLabels(headers)
    t.setRootIsDecorated(False)
    t.setSelectionMode(QAbstractItemView.SingleSelection)
    h = t.header()
    h.setStretchLastSection(False)
    for i in range(len(headers)):
        h.setSectionResizeMode(i, QHeaderView.Stretch if i == stretch else QHeaderView.ResizeToContents)
    t.setMinimumHeight(80)
    t.setMaximumHeight(220)
    t.setMinimumWidth(0)
    return t


def _clock_text(secs):
    """Elapsed time as a clock: 0:42, 12:05, 1:02:03."""
    secs = int(secs)
    h, m, s = secs // 3600, secs // 60 % 60, secs % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _left_text(secs):
    """Time left, as round as an estimate deserves: about 40 s, about 3 min, about 1 h 20 min."""
    if secs < 10:
        return "a few seconds left"
    if secs < 60:
        return f"about {int(round(secs / 5) * 5)} s left"
    mins = int(round(secs / 60))
    if mins < 60:
        return f"about {mins} min left"
    return f"about {mins // 60} h {mins % 60:02d} min left"


def _size_text(size):
    mb = size / 2 ** 20
    return f"{mb / 1024:.1f} GB" if mb >= 1024 else f"{mb:.0f} MB"


class _FillCombo(QComboBox):
    """A slim dropdown whose items (after its first, fixed one) are filled again just before it opens: trained
    models and layers change meanwhile. Item data are strings."""

    def __init__(self, first):
        super().__init__()
        self.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(5)
        self.first = first
        self.filler = lambda: []                     # [(text, data)]
        self.addItem(first, None)

    def fill(self):
        keep = self.currentData()
        self.blockSignals(True)
        try:
            self.clear()
            self.addItem(self.first, None)
            for text, data in self.filler():
                self.addItem(text, data)
            i = self.findData(keep) if keep is not None else 0
            self.setCurrentIndex(max(0, i))
        finally:
            self.blockSignals(False)
        if self.currentData() != keep:                # what was picked is gone: back to the first
            self.currentIndexChanged.emit(self.currentIndex())

    def showPopup(self):
        self.fill()
        super().showPopup()


class SlidesChoice:
    """A section's Slides dropdown: This slide, the chosen slides (shared by the tab), or Choose slides…"""

    def __init__(self, tab):
        self.tab = tab
        self.combo = _slim_combo([])
        self.combo.addItem("This slide", "this")
        self.combo.addItem("Chosen slides", "chosen")
        self.combo.addItem("Choose slides…", "pick")
        self.combo.setToolTip("Slides\nThis slide, or slides you choose")
        self._last = 0
        self.combo.activated.connect(self._picked)

    def _picked(self, i):
        if self.combo.itemData(i) == "pick":
            if self.tab.choose_slides():
                self.combo.setCurrentIndex(1)
            else:
                self.combo.setCurrentIndex(self._last)
        self._last = self.combo.currentIndex()
        self.tab._update_count()

    def update(self, n):
        self.combo.setItemText(1, f"Chosen slides ({n:,})")
        if not n and self.combo.currentIndex() == 1:
            self.combo.setCurrentIndex(0)
            self._last = 0

    def slides(self):
        """The slides this section's run is for."""
        if self.combo.currentData() == "chosen" and self.tab.checked_slides():
            return self.tab.checked_slides()
        active = self.tab.active_slide()
        return [active] if active is not None else []


class ExploreTab(Page):
    """Explore: embeddings (saved per slide, made once on the graphics card) and what is done with them: PCA
    colors (similar tissue, similar colors; saved as profiles, each slide's map an analysis result shown with
    the left toolbar's Analysis results button)."""
    runRequested = Signal(list, object, bool, str)   # slides, saved profile id (None: a new one), remove slide
                                                     # means, scale ("coarse" / "fine")
    embedRequested = Signal(list, str)               # slides, scale (Slides…: only missing ones are made)
    embedHereRequested = Signal(list, str)           # the open slide, scale (Create: made again if their tissue
                                                     # mask isn't the one chosen now)
    cancelRequested = Signal()

    NEW = "New colors"

    def __init__(self):
        super().__init__()
        self.library_provider = lambda: ([], None)   # the main window: (the library's root folders, the open slide)
        self.db_selection_provider = lambda: []      # the main window: the database panel's selection
        self.embedding_status_provider = lambda slides, scale: (0, 0)   # the main window: (have, bytes)
        self.embedding_mask_provider = lambda slide, scale: None        # the main window: the saved embeddings' mask
        self.mask_id_provider = lambda: "auto"       # the main window: the mask the Tissue / Inside choices make
        self._mask_id = "auto"
        self.host = None                            # explore_host.ExploreHost: clusters, similar, prediction
        self._chosen = []                            # the chosen slides (the sections' "Chosen slides")
        self.choices = []                            # every section's Slides dropdown
        self.run_buttons = []                        # every section's Run: grayed out without embeddings
        self.folds = []                              # the analyses (one open at a time)

        # ---- the LLM assistant: a chat about DIVA (assistant.py)
        from .assistant import ChatBox
        self.llm_fold = s = self.add(FoldSection("LLM assistant"))
        self.chat = s.add(ChatBox())

        # ---- embeddings
        self.embed_fold = s = self.add(FoldSection("Create embeddings"))
        self.emb_status = label("", "dim", wrap=True)
        self.emb_status.setToolTip("Embeddings\nWhat the AI sees in each patch, saved per slide")
        s.add(self.emb_status)
        self.scale_combo = _slim_combo([])
        self.scale_combo.addItem("Coarse (1 µm/px)", "coarse")
        self.scale_combo.addItem("Fine (0.25 µm/px)", "fine")
        self.scale_combo.setToolTip("Coarse: every 16 µm, quick\nFine: every 4 µm, about 16× slower")
        self.scale_combo.currentIndexChanged.connect(lambda _i: self._update_count())
        s.add(form_row("Scale", self.scale_combo))
        self.tissue_combo = _FillCombo("Automatic")
        self.tissue_combo.setToolTip("Tissue\nFound by its color, or by a trained area model's class")
        self.inside_combo = _FillCombo("All tissue")
        self.inside_combo.setToolTip("Inside\nOnly the tissue inside a layer's shapes")
        for c in (self.tissue_combo, self.inside_combo):
            c.currentIndexChanged.connect(lambda _i: self._mask_changed())
        s.add(form_row("Tissue", self.tissue_combo))
        s.add(form_row("Inside", self.inside_combo))
        self.embed_btn = button("Create for open slide", icon="layers")
        self.embed_btn.clicked.connect(self._embed)
        self.slides_btn = button("Choose slides…")
        self.slides_btn.setToolTip("Slides…\nChoose slides to make embeddings for")
        self.slides_btn.clicked.connect(self._embed_slides)
        for bt in (self.embed_btn, self.slides_btn):
            bt.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            bt.setMinimumWidth(0)
        s.add(self.embed_btn)
        s.add(self.slides_btn)
        self.emb_selection = label("", "dim", wrap=True)
        s.add(self.emb_selection)

        # ---- PCA feature colors
        s = self.fold("PCA feature map")
        s.add(label("Colors tissue by similarity", "dim", wrap=True))
        self.profile_combo = _slim_combo([self.NEW])
        self.profile_combo.setToolTip("Colors\nNew from these slides, or a saved profile's")
        self.profile_combo.currentIndexChanged.connect(lambda _i: self._profile_changed())
        s.add(form_row("Colors", self.profile_combo))
        self.pca_slides = self.choice()
        s.add(form_row("Slides", self.pca_slides.combo))
        self.center = QCheckBox("Even out stain differences")
        self.center.setChecked(True)
        self.center.setToolTip("Even out stain differences\nIgnore stain / scanner differences between slides")
        s.add(self.center)
        self.run_btn = self.run_button(self._run)
        s.add(self.run_btn)

        # ---- clusters
        s = self.fold("K-means clustering")
        s.add(label("Groups tissue that looks alike", "dim", wrap=True))
        self.cl_combo = _slim_combo([])
        self.cl_combo.setToolTip("Clustering\nNew, or a saved one's clusters")
        self.cl_combo.currentIndexChanged.connect(lambda _i: self._clustering_changed())
        s.add(form_row("Clustering", self.cl_combo))
        self.cl_k = _slim_combo([str(k) for k in range(2, 31)])
        self.cl_k.setCurrentText("10")
        self.cl_k.setToolTip("Clusters\nHow many groups (merge them later)")
        s.add(form_row("Clusters", self.cl_k))
        self.cl_slides = self.choice()
        s.add(form_row("Slides", self.cl_slides.combo))
        self.cl_center = QCheckBox("Even out stain differences")
        self.cl_center.setChecked(True)
        self.cl_center.setToolTip("Even out stain differences\nIgnore stain / scanner differences between slides")
        s.add(self.cl_center)
        self.cl_run = self.run_button(self._run_clusters)
        s.add(self.cl_run)
        self.cl_note = label("", "faint", wrap=True)
        s.add(self.cl_note)
        self.cl_list = _table(["CLUSTER", "SHARE"])
        self.cl_list.setToolTip("Clusters\nTick: show. Right-click: rename, color, merge, examples, layer")
        self.cl_list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.cl_list.customContextMenuRequested.connect(self._cluster_menu)
        self.cl_list.itemChanged.connect(self._cluster_ticked)
        s.add(self.cl_list)
        self.cl_table_btn = button("Slides table…")
        self.cl_table_btn.setToolTip("Slides table\nEach slide's share of every cluster, with CSV export")
        self.cl_table_btn.clicked.connect(lambda: self.host and self.host.cluster_table())
        s.add(row(self.cl_table_btn, None))
        self._quiet = False

        # ---- similar tissue
        s = self.fold("Morphology search")
        s.add(label("Finds tissue like an example", "dim", wrap=True))
        self.sim_pick = button("Pick example", icon="crosshair")
        self.sim_pick.setCheckable(True)
        self.sim_pick.setToolTip("Pick example\nClick the slide. Shift: add to it. Esc: stop")
        self.sim_pick.toggled.connect(lambda on: self.host and self.host.set_pick(on))
        self.sim_shapes = button("Use selected shapes")
        self.sim_shapes.setToolTip("Use selected shapes\nTheir tissue is the example")
        self.sim_shapes.clicked.connect(lambda: self.host and self.host.example_from_shapes())
        for b in (self.sim_pick, self.sim_shapes):
            b.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            b.setMinimumWidth(0)
            self.run_buttons.append(b)
        s.add(self.sim_pick)
        s.add(self.sim_shapes)
        self.sim_note = label("No example yet", "faint", wrap=True)
        s.add(self.sim_note)
        self.sim_slider = QSlider(Qt.Horizontal)
        self.sim_slider.setRange(0, 100)
        self.sim_slider.setValue(80)
        self.sim_slider.setToolTip("Show above\nFade the tissue below it")
        self.sim_slider.valueChanged.connect(lambda v: self.host and self.host.set_threshold(v))
        self.sim_value = label("80%", "faint")
        self.sim_value.setFixedWidth(34)
        s.add(form_row("Show above", row(self.sim_slider, self.sim_value)))
        self.sim_layer = button("Make layer")
        self.sim_layer.setToolTip("Make layer\nThe tissue shown at full strength, as a layer")
        self.sim_layer.clicked.connect(lambda: self.host and self.host.similar_layer())
        self.sim_keep = button("Keep")
        self.sim_keep.setToolTip("Keep\nSave the heat map as an analysis result")
        self.sim_keep.clicked.connect(lambda: self.host and self.host.keep_similar())
        for b in (self.sim_layer, self.sim_keep):
            b.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            b.setMinimumWidth(0)
        s.add(row(self.sim_layer, self.sim_keep))
        self.sim_slides = self.choice()
        self.sim_slides.combo.setCurrentIndex(1)
        s.add(form_row("Search in", self.sim_slides.combo))
        self.sim_run = self.run_button(lambda: self.host and self.host.search_slides(self.sim_slides.slides()),
                                       "Score slides")
        s.add(self.sim_run)
        self.sim_results = button("Results…")
        self.sim_results.setToolTip("Results\nThe last search's slides, with their heat maps")
        self.sim_results.clicked.connect(lambda: self.host and self.host.show_results())
        self.sim_results.setVisible(False)
        s.add(self.sim_results)
        self.set_example(None)

        # ---- MIL classification
        s = self.fold("MIL classifier")
        s.add(label("Finds the tissue that marks each slide label", "dim", wrap=True))
        self.pr_field = _slim_combo([])
        self.pr_field.setToolTip("Label\nWhat to predict (set in Labels…)")
        self.pr_field.currentIndexChanged.connect(lambda _i: self.host and self.host.field_changed())
        s.add(form_row("Label", self.pr_field))
        self.pr_counts = label("", "dim", wrap=True)
        s.add(self.pr_counts)
        self.pr_requirements = label("", "dim", wrap=True)
        s.add(self.pr_requirements)
        self.pr_labels = button("Labels…", icon="tag")
        self.pr_labels.setToolTip("Labels\nGive slides values (and patients)")
        self.pr_labels.clicked.connect(lambda: self.host and self.host.label_slides([]))
        self.pr_train = button("Train", icon="play")
        self.pr_train.setToolTip("Train\nFrom the labeled slides, checked by cross-validation")
        self.pr_train.clicked.connect(lambda: self.host and self.host.train_prediction())
        for b in (self.pr_labels, self.pr_train):
            b.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            b.setMinimumWidth(0)
        s.add(row(self.pr_labels, self.pr_train))
        self.pr_result = label("", "dim", wrap=True)
        s.add(self.pr_result)
        self.pr_model = _slim_combo([])
        self.pr_model.setToolTip("Model\nA trained MIL model")
        self.pr_model.currentIndexChanged.connect(lambda _i: self.host and self.host.model_changed())
        s.add(form_row("Model", self.pr_model))
        self.pr_slides = self.choice()
        s.add(form_row("Slides", self.pr_slides.combo))
        self.pr_run = self.run_button(lambda: self.host and self.host.run_prediction(self.pr_slides.slides()),
                                      "Classify")
        s.add(self.pr_run)

        # ---- progress (any job of this tab)
        self.progress_box = s = self.add(Section("Progress"))
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(6)
        self.status = label("", "dim", wrap=True)          # what it is doing
        # the numbers, one steady line: done % (left, the main number), then time so far and time left;
        # digits all one width so the line doesn't jitter as they change
        f = theme.font(11)
        try:
            f.setFeature(QFont.Tag("tnum"), 1)
        except Exception:
            pass
        self.pct = label("", "kvValue")
        self.pct.setFont(theme.font(13, QFont.DemiBold))
        self.times = label("", "faint")
        self.times.setFont(f)
        self.times.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.times.setToolTip("Time so far and estimated time left")
        self.cancel_btn = button("Cancel")
        self.cancel_btn.clicked.connect(self.cancelRequested.emit)
        for w in (self.progress, self.cancel_btn, self.pct, self.times):
            w.hide()
        s.add(self.progress)
        s.add(row(self.pct, None, self.times))
        s.add(self.status)
        s.add(row(self.cancel_btn, None))
        self._t0, self._frac, self._samples, self._eta = 0.0, 0.0, [], None
        self._clock = QTimer(self, interval=1000, timeout=self._tick)   # the times count on between progress steps
        s.hide()
        self.finish()

    # ---- building blocks for the analyses' sections
    def fold(self, title):
        """An analysis's section (one open at a time; all folded when DIVA starts)."""
        return self.add(FoldSection(title, self.folds))

    def choice(self):
        c = SlidesChoice(self)
        self.choices.append(c)
        return c

    def run_button(self, slot, text="Run"):
        b = button(text, primary=True, icon="play")
        b.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        b.clicked.connect(slot)
        self.run_buttons.append(b)
        return b


    # ---- slides
    def showEvent(self, e):
        super().showEvent(e)
        self._update_count()

    def active_slide(self):
        return self.library_provider()[1]

    def scale(self):
        return self.scale_combo.currentData()

    def checked_slides(self):
        return list(self._chosen)

    def set_checked(self, slides):
        self._chosen = list(dict.fromkeys(slides))   # in order, once each
        self._update_count()

    def picker(self):
        """The Choose slides dialog (not shown yet)."""
        roots, _active = self.library_provider()
        return SlidePicker(roots, self.checked_slides(), self.window(), from_db=self.db_selection_provider)

    def choose_slides(self):
        """Choose slides; True when chosen (the dialog accepted)."""
        dlg = self.picker()
        try:
            from .dialogs import dark_title_bar
            dark_title_bar(dlg)
        except Exception:
            pass
        if dlg.exec() == QDialog.Accepted:
            self.set_checked(dlg.chosen())
            return True
        return False

    def refresh(self):
        """The open slide changed (or its embeddings did)."""
        self._update_count()
        if self.host is not None:
            self.host.refresh_lists()

    def _update_count(self):
        n = len(self._chosen)
        for c in self.choices:
            c.update(n)
        busy = self.cancel_btn.isVisible()
        active = self.active_slide()
        selected = getattr(self, "selected_rows_provider", lambda: ())()
        open_name = f"Open: {active.name}" if active is not None else ""
        rows = f"{len(selected):,} library row{'s' if len(selected) != 1 else ''} selected" if selected else ""
        self.emb_selection.setText("\n".join(text for text in (open_name, rows) if text))
        self.emb_selection.setVisible(bool(open_name or rows))
        have, size = self.embedding_status_provider([active], self.scale()) if active is not None else (0, 0)
        stored = self.embedding_mask_provider(active, self.scale()) if have else None
        other = bool(have) and stored != self._mask_id
        if active is None:
            self.emb_status.setText("No slide open")
        elif have:
            self.emb_status.setText(f"This slide: ready ({_size_text(size)})" + (
                "" if not other else " (from an older DIVA)" if stored == "auto-v1" else " (other tissue mask)"))
        else:
            self.emb_status.setText("This slide: none at this scale")
        self.embed_btn.setEnabled(active is not None and (not have or other) and not busy)
        self.embed_btn.setToolTip("Create\nEmbeddings for the open slide" if not have else
                                  "Create\nMake them again, as now" if other else
                                  "Create\nThis slide has them already")
        self.slides_btn.setEnabled(not busy)
        why = ("Run\nOpen a slide first" if active is None else
               "Run\nCreate embeddings for this slide first" if not have else "")
        for b in self.run_buttons:
            b.setEnabled(bool(have) and not busy)
            if not hasattr(b, "_tip"):
                b._tip = b.toolTip() or f"{b.text()}\nQueued in the Jobs menu"
            b.setToolTip(why.replace("Run", b.text(), 1) if why else b._tip)
        if not have and self.sim_pick.isChecked():
            self.sim_pick.setChecked(False)
        can_train = self.host is not None and self.host.can_train()
        self.pr_train.setEnabled(not busy and can_train)
        self.pr_requirements.setText(
            "Train makes any missing embeddings"
            if can_train else "Needs two label values, two slides each (Labels…)")
        self.pr_requirements.setVisible(can_train or bool(self.pr_field.currentText()))   # else the line above says it
        self.pr_run.setEnabled(self.pr_run.isEnabled() and self.pr_model.currentData() is not None)
        self.cl_k.setEnabled(not busy and self.cl_combo.currentData() is None)
        self.cl_center.setEnabled(not busy and self.cl_combo.currentData() is None)

    # ---- PCA profiles (filled by the main window)
    def set_profiles(self, profiles):
        """Saved profiles: [(id, name, created, params)], newest first."""
        keep = self.profile_combo.currentData()
        self.profile_combo.blockSignals(True)
        self.profile_combo.clear()
        self.profile_combo.addItem(self.NEW, None)
        for pid, name, _created, params in profiles:
            n = len(params.get("slides", []))
            mpp = params.get("mpp")
            at = f", {mpp:g} µm/px" if mpp else ""
            self.profile_combo.addItem(f"{name} ({n} slide{'s' if n != 1 else ''}{at})", pid)
        i = self.profile_combo.findData(keep)
        self.profile_combo.setCurrentIndex(max(0, i))
        self.profile_combo.blockSignals(False)
        self._profile_changed()

    def _profile_changed(self):
        new = self.profile_combo.currentData() is None      # a saved profile decides these itself
        self.center.setEnabled(new)

    def mask_choice(self):
        """(Tissue: None for automatic, else "model id:class index"; Inside: None, else a layer name)."""
        return self.tissue_combo.currentData(), self.inside_combo.currentData()

    def _mask_changed(self):
        self._mask_id = self.mask_id_provider()
        self._update_count()

    def _embed(self):
        active = self.active_slide()
        if active is not None:
            self.embedHereRequested.emit([active], self.scale())

    def _embed_slides(self):
        if self.choose_slides() and self._chosen:
            self.embedRequested.emit(self.checked_slides(), self.scale())

    def _run(self):
        slides = self.pca_slides.slides()
        if slides:
            self.runRequested.emit(slides, self.profile_combo.currentData(), self.center.isChecked(), self.scale())

    # ---- clusters
    NEW_CLUSTERING = "New clustering"

    def set_clusterings(self, items, select=None):
        """Saved clusterings: [(id, name, created, params)], newest first; `select`: one to pick."""
        keep = select if select is not None else self.cl_combo.currentData()
        self.cl_combo.blockSignals(True)
        self.cl_combo.clear()
        self.cl_combo.addItem(self.NEW_CLUSTERING, None)
        for cid, name, _c, p in items:
            n = len(p.get("slides", []))
            self.cl_combo.addItem(f"{name} ({p.get('k', '?')}, {n} slide{'s' if n != 1 else ''})", cid)
        self.cl_combo.setCurrentIndex(max(0, self.cl_combo.findData(keep)))
        self.cl_combo.blockSignals(False)
        self._clustering_changed()

    def _clustering_changed(self):
        self._update_count()
        if self.host is not None:
            self.host.refresh_clusters()

    def _run_clusters(self):
        slides = self.cl_slides.slides()
        if slides and self.host is not None:
            self.host.run_clusters(slides, self.cl_combo.currentData(), int(self.cl_k.currentText()),
                                   self.cl_center.isChecked(), self.scale())

    def show_clusters(self, prof, shares=None, hidden=(), note=""):
        """The cluster list: a clustering's clusters (name, color, share on the open slide, ticked when shown)."""
        self._quiet = True
        try:
            self.cl_list.clear()
            if prof is not None:
                for k, (name, col) in enumerate(zip(prof["names"], prof["colors"])):
                    sh = "" if shares is None or k >= len(shares) else f"{shares[k] * 100:.1f}%"
                    it = QTreeWidgetItem([name, sh])
                    it.setIcon(0, swatch_icon(col, 10))
                    it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
                    it.setCheckState(0, Qt.Unchecked if k in hidden else Qt.Checked)
                    it.setTextAlignment(1, Qt.AlignRight | Qt.AlignVCenter)
                    it.setData(0, Qt.UserRole, k)
                    self.cl_list.addTopLevelItem(it)
        finally:
            self._quiet = False
        self.cl_list.setVisible(prof is not None)
        self.cl_table_btn.setVisible(prof is not None)
        self.cl_note.setText(note)
        self.cl_note.setVisible(bool(note))

    def _cluster_ticked(self, it, col):
        if self._quiet or col != 0 or self.host is None:
            return
        self.host.set_cluster_shown(int(it.data(0, Qt.UserRole)), it.checkState(0) == Qt.Checked)

    def _cluster_menu(self, pos):
        it = self.cl_list.itemAt(pos)
        if it is not None and self.host is not None:
            self.host.cluster_menu(int(it.data(0, Qt.UserRole)), self.cl_list.viewport().mapToGlobal(pos))

    # ---- similar tissue
    def set_example(self, text):
        """What the example is ("3 patches on CMU-1.svs"), or None: no example (the slider and buttons off)."""
        self.sim_note.setText(f"Similarity preview: {text}" if text else "Pick an example to preview similar tissue")
        for w in (self.sim_slider, self.sim_layer, self.sim_keep):
            w.setEnabled(text is not None)

    def set_results(self, n):
        """A search finished with `n` slides: its Results… button (the window opens by itself)."""
        self.sim_results.setText(f"Scored slides ({n:,})…")
        self.sim_results.setVisible(n > 0)

    # ---- MIL classification
    def set_fields(self, fields, current=None):
        keep = current or self.pr_field.currentText()
        self.pr_field.blockSignals(True)
        self.pr_field.clear()
        self.pr_field.addItems(fields)
        if keep in fields:
            self.pr_field.setCurrentText(keep)
        self.pr_field.blockSignals(False)

    def set_models(self, items, select=None):
        """Saved MIL models: [(id, name, created, params)], newest first."""
        keep = select if select is not None else self.pr_model.currentData()
        self.pr_model.blockSignals(True)
        self.pr_model.clear()
        for mid, name, _c, _p in items:
            self.pr_model.addItem(name, mid)
        if not items:
            self.pr_model.addItem("None trained yet", None)
        self.pr_model.setCurrentIndex(max(0, self.pr_model.findData(keep)))
        self.pr_model.blockSignals(False)
        self._update_count()

    # ---- a run
    def set_running(self, on):
        import time as _time
        self.progress.setVisible(on)
        self.cancel_btn.setVisible(on)
        self.progress.setValue(0)
        self.pct.setVisible(True)
        self.times.setVisible(True)
        if on:
            self._t0, self._frac, self._samples, self._eta = _time.perf_counter(), 0.0, [], None
            self._clock.start()
            self._tick()
        else:
            self._clock.stop()
            self.pct.setVisible(False)
            took = _time.perf_counter() - self._t0
            self.times.setText(f"took {_clock_text(took)}")
        self._update_count()
        if on:
            self.progress_box.show()
        self.profile_combo.setEnabled(not on)
        self.scale_combo.setEnabled(not on)
        for c in self.choices:
            c.combo.setEnabled(not on)
        if not on:
            self._profile_changed()

    def set_progress(self, text, frac):
        import time as _time
        self.status.setText(text)
        frac = max(self._frac, min(1.0, float(frac)))      # never goes backwards
        self._frac = frac
        self.progress.setValue(int(frac * 1000))
        now = _time.perf_counter()
        self._samples.append((now, frac))
        self._samples = [x for x in self._samples if now - x[0] <= 30] or self._samples[-1:]
        self._tick()

    ETA_AFTER_S, ETA_AFTER_FRAC = 5.0, 0.02             # no estimate until there is a pace to go by

    def _tick(self):
        """Once a second (and on each step): done %, time so far, time left."""
        import time as _time
        now = _time.perf_counter()
        el = now - self._t0
        self.pct.setText(f"{int(self._frac * 100)} %")
        left = None
        s = self._samples
        if el >= self.ETA_AFTER_S and self._frac >= self.ETA_AFTER_FRAC and len(s) >= 2 and s[-1][0] - s[0][0] >= 2:
            rate = (s[-1][1] - s[0][1]) / (s[-1][0] - s[0][0])          # recent pace (last 30 s)
            if rate > 0:
                fresh = (1 - self._frac) / rate - (now - s[-1][0])        # counting down since the last step
                # smoothed so it doesn't jump about: mostly the running estimate, counted down, nudged by the new one
                self._eta = fresh if self._eta is None else 0.75 * (self._eta - 1.0) + 0.25 * fresh
                left = max(0.0, self._eta)
        tail = f", {_left_text(left)}" if left is not None else ", estimating time left…"
        self.times.setText(f"{_clock_text(el)} elapsed{tail}")

    def set_status(self, text):
        if text:
            sessionlog.log("message", f"Explore tab: {text}")
        self.status.setText(text)
        self.progress_box.setVisible(bool(text) or self.cancel_btn.isVisible())
