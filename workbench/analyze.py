"""Analyze…: the one window with everything that can be run on slides (the ready-made analyses, then the saved
models), and the tissue finder's job. What each entry does lives with its owner (app.MainWindow.analyses)."""

import time

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QHeaderView, QTreeWidget, QTreeWidgetItem, QVBoxLayout

from . import features, runs, sessionlog, theme, tissue_model
from .chrome import PanelDialog, _buttons
from .widgets import data_table, label

READY, SAVED = "Ready to use", "Your models"
TISSUE = {"id": None, "name": "Tissue", "kind": "tissue", "min_area": 0.0, "mpp": features.MASK_MPP,
          "classes": [{"name": "Tissue", "color": "#4fc3c8"}]}


class AnalyzeDialog(PanelDialog):
    """Pick what to run on `slides`. `entries`: [{"key", "group", "name", "about", "go": f(), "asks": it has its own
    settings to choose next, "why": why it can't run now, or None}]. `chosen()` is the entry picked."""

    def __init__(self, slides, entries, last=None, parent=None):
        super().__init__(parent, resizable=True)
        self.slides = list(slides)
        n = len(self.slides)
        self.setWindowTitle(f"Analyze {n} slides" if n != 1 else f"Analyze {self.slides[0].name}")
        v = QVBoxLayout(self.body)
        v.setContentsMargins(20, 4, 20, 16)
        v.setSpacing(10)
        self.list = data_table(QTreeWidget())
        self.list.setHeaderLabels(["ANALYSIS", "WHAT IT DOES"])
        self.list.setRootIsDecorated(False)
        self.list.setIndentation(0)
        self.list.setAlternatingRowColors(False)
        hd = self.list.header()
        hd.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hd.setSectionResizeMode(1, QHeaderView.Stretch)
        self.rows, group = [], None
        for e in entries:
            if e["group"] != group:
                group = e["group"]
                self._heading(group)
            it = QTreeWidgetItem(self.list, [e["name"], e["why"] or e["about"]])
            it.setData(0, Qt.UserRole, e)
            it.setToolTip(0, e["name"])
            it.setToolTip(1, e["why"] or e["about"])
            if e["why"]:
                it.setFlags(Qt.NoItemFlags)
                it.setForeground(0, QColor(theme.TEXT_FAINT))
                it.setForeground(1, QColor(theme.TEXT_FAINT))
            else:
                it.setForeground(1, QColor(theme.TEXT_DIM))
            self.rows.append(it)
        v.addWidget(self.list, 1)
        self.hint = label("Models you make in the Train tab are listed here too", "dim")
        self.hint.setVisible(not any(e["group"] == SAVED for e in entries))
        v.addWidget(self.hint)
        buttons, self.ok, _cancel = _buttons(self, "Run")
        v.addLayout(buttons)
        self.list.currentItemChanged.connect(lambda *_: self._picked())
        self.list.itemDoubleClicked.connect(lambda *_: self.ok.isEnabled() and self.accept())
        usable = [it for it in self.rows if it.data(0, Qt.UserRole)["why"] is None]
        self.list.setCurrentItem(next((it for it in usable if it.data(0, Qt.UserRole)["key"] == last),
                                      usable[0] if usable else None))
        self._picked()
        self.resize(620, min(640, 160 + 25 * self.list.topLevelItemCount()))

    def _heading(self, text):
        it = QTreeWidgetItem(self.list, [text])
        it.setFlags(Qt.ItemIsEnabled)
        it.setFirstColumnSpanned(True)
        f = it.font(0)
        f.setBold(True)
        it.setFont(0, f)

    def chosen(self):
        it = self.list.currentItem()
        e = it.data(0, Qt.UserRole) if it is not None else None
        return e if e and e["why"] is None else None

    def _picked(self):
        e, n = self.chosen(), len(self.slides)
        self.ok.setEnabled(e is not None)
        self.ok.setText("Next…" if e and e["asks"] else f"Run on {n} slides" if n != 1 else "Run")


class TissueJob(tissue_model.RunJob):
    """Where the tissue is on one slide, by its color (features.tissue_mask), as an area result with one class."""

    def __init__(self, slide):
        super().__init__(TISSUE, slide)

    def _run(self):
        t0 = time.perf_counter()
        try:
            self.slide.open()
            self.progress.emit(f"Finding tissue on {self.slide.name}", -1.0)
            mask = features.tissue_mask(self.slide)
            if self._cancel.is_set():
                raise RuntimeError("Canceled")
            if not mask.any():
                raise RuntimeError("no tissue found")
            cells = np.where(mask, 0, 255).astype(np.uint8)
            px = self.slide.width / cells.shape[1]
            summary, objs = runs.area_stats(cells, px, self.slide.mpp, TISSUE["classes"])
            self.finished.emit({"slide": self.slide, "cells": cells, "px": px, "origin": (0, 0), "summary": summary,
                                "objects": objs, "secs": time.perf_counter() - t0, "device": "CPU"})
        except Exception as e:
            sessionlog.failure(f"finding tissue on {self.slide.name}", e)
            self.failed.emit(str(e))
